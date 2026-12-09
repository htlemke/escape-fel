"""
Event Synchronous Categorisation And Processing Environment — new generation.

Improvements over escape_stream.py:
  - EventWorker uses threading.Event for clean stop signalling; fixes the
    deprecated Thread.isAlive() call (now is_alive()).
  - The event loop does not crash when no channels are registered — it simply
    yields NullEvents until a channel is added.
  - Stream API mirrors escape.Array:
        Stream('channel', ew)                      short constructor
        i[pump]                                    filter by boolean stream
        i[~pump]                                   logical NOT filter
        t.digitize(bins).categorize(i / i0)        bin by another channel
        stream.categorize(other)                   share scan structure
  - StreamContext: a context manager (and figure-close hook) that controls
    which Stream objects are accumulating.  Create it with
        ctx = StreamContext(i0, intensity)
    or use the per-object shorthand
        ctx = i0.acquire()
    then:
        with ctx:               # accumulate for the duration of the block
            ...
        ctx.tie_to_figure(fig)  # auto-stop when the figure window closes
"""

import contextlib
import threading
import time
import operator
import weakref
from collections import deque

import numpy as np
import matplotlib.pyplot as plt

from escape.storage.lineage import Param

from .es_wrappers import EventHandler_SFEL, LocalEventHandler
from . import plots
from . import tools
from .testStream import createStream

try:
    from .es_wrappers_datahub import DataHubEventHandler, DataHubLocalEventHandler
    _HAS_DATAHUB = True
except Exception:
    _HAS_DATAHUB = False


# ---------------------------------------------------------------------------
# TestStream helper
# ---------------------------------------------------------------------------

class TestStream:
    """Manage a synthetic bsread test stream in a child process."""

    def __init__(self, port=9999, interval=0.01):
        self.port = port
        self.interval = interval
        self._process = None

    def start(self):
        if self._process is not None and self._process.is_alive():
            print("Test stream already running.")
            return
        from multiprocessing import Process
        self._process = Process(
            target=createStream,
            kwargs=dict(port=self.port, interval=self.interval),
            daemon=True,
        )
        self._process.start()
        print(f"Test stream started on port {self.port}.")

    def stop(self):
        if self._process is not None:
            self._process.terminate()
            self._process.join(timeout=3)
            self._process = None
            print("Test stream stopped.")

    def __repr__(self):
        alive = self._process is not None and self._process.is_alive()
        return f"TestStream(port={self.port}, running={alive})"


# ---------------------------------------------------------------------------
# StreamContext — acquisition lifetime manager
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _held(*streams):
    """Keep *streams* accumulating for the duration of the block, under a
    temporary owner -- used while a plot or tool waits for its first data,
    before the plot object (which then becomes the owner) exists."""
    token = object()
    for s in streams:
        s.accumulate(True, owner=token)
    try:
        yield
    finally:
        for s in streams:
            s.accumulate(False, owner=token)


class StreamContext:
    """Control accumulation lifetime for one or more Stream objects.

    Usage
    -----
    # as a plain context manager:
    with StreamContext(i0, intensity):
        time.sleep(10)

    # tied to a matplotlib figure:
    ctx = StreamContext(i0, intensity)
    ctx.tie_to_figure(fig)   # accumulation stops when the figure is closed
    ctx.start()

    # per-object shorthand:
    with i0.acquire():
        ...
    """

    def __init__(self, *stream_objects):
        self._objects = list(stream_objects)

    def start(self):
        for obj in self._objects:
            obj.accumulate(True, owner=self)

    def stop(self):
        for obj in self._objects:
            obj.accumulate(False, owner=self)

    def tie_to_figure(self, fig):
        """Stop accumulation when *fig* is closed."""
        fig.canvas.mpl_connect("close_event", lambda _e: self.stop())
        return self

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()

    def add(self, stream):
        self._objects.append(stream)


# ---------------------------------------------------------------------------
# Scan — lightweight per-step bookkeeping
# ---------------------------------------------------------------------------

class Scan:
    """Partitions a live Stream's events into steps keyed by one or more parameters.

    ``parameters`` is normally one or more other ``Stream`` objects (e.g. from
    ``key_stream.digitize(bins).categorize(other)``), but each parameter only
    needs to duck-type ``.name`` and ``._getEventData()`` — it does not have to
    be a real bsread-backed ``Stream``. A small hand-written object with a
    mutable ``.value`` returned from ``_getEventData()`` works today as a way
    to bin live data by an *externally driven* state (e.g. "which step of an
    external scan loop is currently open") rather than by another channel's
    live value::

        class StepIndexSource:
            name = "step_index"
            def __init__(self):
                self.value = 0
            def _getEventData(self):
                return self.value

        step_src = StepIndexSource()
        shared_scan = Scan(parameters=[step_src])   # open, dynamic bins
        binned = Stream(source=raw_stream._source, scan=shared_scan)
        # elsewhere: step_src.value = next_step_index

    Multiple ``Stream``s may safely share one such open-ended, growing
    ``Scan`` (each gets its own ``DataManager``, which grows its own per-step
    buffers to match the shared step index regardless of which Stream's data
    reaches a given step first).
    """

    def __init__(self, parameters=None, values=None, precision=None, sortValues=True):
        self._parameters = parameters
        self._sortValues = sortValues

        if parameters is None:
            self._parameterNames = None
            self._precision = None
            self._values = [None]
        else:
            self._parameterNames = [tp.name for tp in parameters]
            # (`precision or {}` would raise for an ndarray of >1 entries --
            # exactly what copy() passes for a multi-parameter Scan.)
            if precision is None or (not isinstance(precision, np.ndarray) and not precision):
                precision = {}
            self._applyPrecision(precision)
            self._values = values if values is not None else []

    def _applyPrecision(self, precision):
        if isinstance(precision, np.ndarray):
            self._precision = precision
        else:
            self._precision = np.zeros(len(self._parameters))
            for key, val in precision.items():
                if key in self._parameterNames:
                    self._precision[self._parameterNames.index(key)] = val

    def _roundParameters(self, parValues):
        pv = np.asarray(parValues, dtype=float)
        ind = self._precision.nonzero()[0]
        if len(ind):
            pv[ind] = np.round(pv[ind] / self._precision[ind]) * self._precision[ind]
        return tuple(pv)

    def _par_values(self):
        """This pulse's parameter values as a float array, or None if any of
        them is missing (``None``, i.e. that channel has no data on this
        pulse) or NaN."""
        vals = [tp._getEventData() for tp in self._parameters]
        if any(v is None for v in vals):
            return None
        vals = np.asarray(vals, dtype=float)
        return None if np.isnan(vals).any() else vals

    def _isValid(self):
        if self._parameters is None:
            return True
        return self._par_values() is not None

    def _append(self):
        """Return (is_new_step, step_index).  None, None if scan values are invalid."""
        if self._parameters is None:
            return False, 0
        parValues = self._par_values()
        if parValues is None:
            return None, None
        parValues = self._roundParameters(parValues)
        if parValues in self._values:
            return False, self._values.index(parValues)
        self._values.append(parValues)
        return True, len(self._values) - 1

    def keys(self):
        return self._parameterNames

    def copy(self):
        return Scan(
            parameters=self._parameters,
            values=list(self._values),
            precision=self._precision,
        )

    def __len__(self):
        return len(self._values)

    def __getitem__(self, item):
        try:
            arr = np.asarray(self._values)
            if isinstance(item, (slice, int)):
                return arr.T[item]
            if isinstance(item, str):
                return arr.T[self._parameterNames.index(item)]
        except Exception:
            return []


class _BinState:
    """Shared state of a *tunable* digitize binning (see :class:`BinScan`).

    Holds the step ``values`` list every Scan copy of this binning shares, and
    the DataManagers accumulating on it. When the bin-edges Param changes,
    the step list is rebuilt in place and those DataManagers are reset --
    the old bins' data no longer means anything under the new bins.
    """

    def __init__(self, param):
        self.param = param
        self.values = self._bin_values()
        self.managers = weakref.WeakSet()
        self._remove = param.observe(self.on_change)

    def _bin_values(self):
        edges = np.asarray(self.param.value, dtype=float)
        return [
            (sum(edges[n : n + 2]) / 2.0, edges[n], edges[n + 1])
            for n in range(len(edges) - 1)
        ]

    def on_change(self):
        new = self._bin_values()
        managers = list(self.managers)
        # Hold every manager's lock so the event thread is not in the middle
        # of an append while the step structure is replaced under it.
        for m in managers:
            m._lock.acquire()
        try:
            self.values[:] = new
            for m in managers:
                m.reset_steps(len(new))
        finally:
            for m in reversed(managers):
                m._lock.release()


class BinScan(Scan):
    """A Scan whose steps are the bins of a :class:`~escape.storage.lineage.Param`
    of bin edges (see :func:`digitizeScan`). ``copy()`` shares the step list and
    state, so every Stream derived from a categorized Stream follows a bin change.
    """

    def __init__(self, parameters, state, precision=None):
        super().__init__(parameters, values=state.values, precision=precision)
        self._state = state

    def copy(self):
        return BinScan(self._parameters, self._state, precision=self._precision)


# ---------------------------------------------------------------------------
# DataManager — per-step circular buffers
# ---------------------------------------------------------------------------

class DataManager:
    def __init__(self, data=None, eventIds=None, maxlen=1000, scan=None):
        if scan is None:
            scan = Scan()
        self.scan = scan
        self._lock = threading.RLock()
        state = getattr(scan, "_state", None)
        if state is not None:  # tunable binning: register to be reset on change
            state.managers.add(self)
        if data is None:
            self._data = [deque(maxlen=maxlen) for _ in range(len(scan._values))]
            self._eventIds = [deque(maxlen=maxlen) for _ in range(len(scan._values))]
        else:
            self._data = data
            self._eventIds = eventIds
            if self._data and self._data[0].maxlen is not None:
                maxlen = self._data[0].maxlen
        # Per-step retention limit, kept explicitly (rather than read back off
        # self._data[0]) so it survives zero-step states and can be changed
        # live via the `maxlen` property below.
        self._maxlen = maxlen
        # True, uncapped per-step event counts -- deliberately tracked separately
        # from len(self._data[step]), which is bounded by each deque's maxlen and
        # so silently stops growing (reporting a flat "maxlen" plateau) once a step
        # has received more than maxlen events. lens() below is the "how many
        # samples are currently retained for stats" view (matches what mean()/
        # median()/centerPerc() actually average over); counts() is the "how many
        # events has this step *ever* received" view that HistPlot needs.
        self._counts = [0] * len(self._data)
        self._lastEventId = None

    def append(self, data, eventId, index=None):
        with self._lock:
            self._append_locked(data, eventId, index)

    def _append_locked(self, data, eventId, index):
        if eventId is None or eventId == self._lastEventId:
            return
        self._lastEventId = eventId
        if index is None:
            doappend, index = self.scan._append()
            if doappend is None:  # invalid/NaN parameter values this event
                return
        # Grow *this* DataManager's own lists to cover `index`, rather than
        # trusting `doappend` (whether the *shared* scan._values grew) -- when
        # multiple Streams share one growing Scan, whichever Stream's data
        # reaches a new step first grows scan._values on behalf of all of
        # them, so a later Stream would see doappend=False for a step its own
        # _data/_eventIds haven't been extended to yet, and index it out of
        # range.
        while len(self._data) <= index:
            self._data.append(deque(maxlen=self._maxlen))
            self._eventIds.append(deque(maxlen=self._maxlen))
            self._counts.append(0)
        step_data = self._data[index]
        if step_data and np.shape(data) != np.shape(step_data[-1]):
            # The channel's per-event shape changed mid-accumulation (e.g. a
            # detector ROI count got reconfigured) -- mean()/std()/median()/
            # centerPerc() etc. all eventually do np.asarray(step_data), which
            # raises an inhomogeneous-shape ValueError once both the old and
            # new shape are present in the same step. Drop the stale,
            # differently-shaped samples rather than let that happen; this
            # step's stats just have fewer samples right after the change,
            # the same way a step naturally does right after it opens.
            step_data.clear()
            self._eventIds[index].clear()
        step_data.append(data)
        self._eventIds[index].append(eventId)
        self._counts[index] += 1

    def clear(self):
        """Discard everything accumulated so far (buffers and counts) but keep
        the step structure. Accumulation carries on with the next event."""
        with self._lock:
            for d, e in zip(self._data, self._eventIds):
                d.clear()
                e.clear()
            self._counts[:] = [0] * len(self._counts)

    def reset_steps(self, n_steps):
        """Discard all data and re-size to ``n_steps`` (empty) steps, in place
        so ``Stream.data``/``eventIds`` keep pointing at these lists."""
        with self._lock:
            self._data[:] = [deque(maxlen=self._maxlen) for _ in range(n_steps)]
            self._eventIds[:] = [deque(maxlen=self._maxlen) for _ in range(n_steps)]
            self._counts[:] = [0] * n_steps

    @property
    def maxlen(self):
        """Max. number of samples retained per step (rolling window)."""
        return self._maxlen

    @maxlen.setter
    def maxlen(self, value):
        """Change the per-step retention limit live, without losing data.

        Every step's buffer is rebuilt in place (so ``Stream.data``/``eventIds``
        keep pointing at the same lists); shrinking keeps the newest samples.
        Growing does not bring back already-evicted samples -- it only lets
        more accumulate from now on.
        """
        value = int(value)
        if value < 1:
            raise ValueError(f"maxlen must be >= 1, got {value}")
        with self._lock:
            if value == self._maxlen:
                return
            self._maxlen = value
            self._data[:] = [deque(d, maxlen=value) for d in self._data]
            self._eventIds[:] = [deque(e, maxlen=value) for e in self._eventIds]

    def ensure_maxlen(self, n):
        """Grow ``maxlen`` to at least *n* (never shrinks)."""
        if n is not None and int(n) > self._maxlen:
            self.maxlen = n

    def _getDataShape(self):
        lens = self.lens()
        if not lens or max(lens) == 0:
            return None
        best = lens.index(max(lens))
        return np.shape(list(self._data[best])[0])

    def __len__(self):
        return sum(self.lens())

    def lens(self):
        """Number of samples currently retained per step (bounded by maxlen).

        This is the sample count actually behind mean()/median()/centerPerc()
        -- once a step exceeds maxlen events, older samples are evicted and
        this stays capped at maxlen. For the true, uncapped per-step event
        count, use counts() instead.
        """
        result = []
        for n, (te, td) in enumerate(zip(self._eventIds, self._data)):
            if len(te) == len(td):
                result.append(len(te))
            else:
                print(f"DataManager: mismatch in step {n}")
                result.append(min(len(te), len(td)))
        return result

    def counts(self):
        """True, uncapped number of events ever appended to each step."""
        return list(self._counts)

    def snapshot(self, with_ids=False):
        """Per-step copies of the retained data, taken under the lock -- safe
        to compute on while the EventWorker keeps appending.

        ``with_ids=True`` returns ``(data, eventIds)`` copied under the *same*
        lock hold. Two separate snapshots would be one append apart, and
        every caller that matches pulses indexes the two lists in parallel.
        """
        with self._lock:
            data = [list(d) for d in self._data]
            if not with_ids:
                return data
            return data, [list(e) for e in self._eventIds]

    def flat(self, with_ids=False):
        """:meth:`snapshot`, flattened across steps, oldest first.

        Use this rather than iterating ``.data``/``.eventIds``: those are the
        live deques the EventWorker appends to, and iterating one while it
        does raises ``RuntimeError: deque mutated during iteration``. In a
        live plot that surfaced as "Live plot update error: deque mutated
        during iteration" on every update that lost the race -- the frame was
        simply dropped, so plots updated intermittently and the more streams
        were running, the worse it got.
        """
        if not with_ids:
            return [v for step in self.snapshot() for v in step]
        data, ids = self.snapshot(with_ids=True)
        return ([v for step in data for v in step],
                [i for step in ids for i in step])

    data = property(lambda self: self._data)
    eventIds = property(lambda self: self._eventIds)


# ---------------------------------------------------------------------------
# Event sources
# ---------------------------------------------------------------------------

class EventSource:
    """Wraps a named bsread channel."""

    def __init__(self, sourceId, eventWorker, unit="a.u."):
        self.name = sourceId
        self.unit = unit
        if eventWorker is None:
            eventWorker = get_default_eventworker()
        self.eventWorker = eventWorker

    def getEventData(self):  # noqa: N802
        return self.eventWorker.event.getFromSource(self.name)


class FilteredEventSource:
    """Event source that only yields data when a mask stream is truthy.

    Used by ``Stream.filter()`` and ``Stream.__getitem__(mask_stream)``.
    The mask is evaluated from the current event, so the mask stream does not
    need to be separately accumulating (though its bsread channel must be
    subscribed; for LocalEventHandler all channels are always received).
    """

    def __init__(self, source, mask_stream, inner_stream=None):
        self._inner = source
        self._mask = mask_stream
        # The Stream `source` was taken from, when known (Stream.filter() always
        # passes it) -- kept alongside the raw `_inner` Source so graph.py can
        # walk the *Stream* graph (picking up e.g. its _graph_parent) instead of
        # just the raw channel(s) `_inner` ultimately resolves to. Optional/None
        # for FilteredEventSource instances built by hand from a bare Source.
        self._inner_stream = inner_stream
        # Include mask name in channel label for clarity
        self.name = f"{source.name}[{mask_stream.name}]"
        self.unit = source.unit
        # The eventWorker for a filtered stream is the same as the data stream's
        self.eventWorker = source.eventWorker

    def getEventData(self):  # noqa: N802
        mask_val = self._mask._getEventData()
        if mask_val:
            return self._inner.getEventData()
        return None


class ProcSource:
    """Source backed by a processing pipeline node."""

    def __init__(self, procObj, eventWorker, returnIndex=0, name=None, unit="a.u."):
        self.name = name or "none"
        self.unit = unit
        self.eventWorker = eventWorker
        self.procObj = procObj
        self.returnIndex = returnIndex

    def getEventData(self):  # noqa: N802
        if self.procObj.getEventData():
            self.procObj.updateChildren(self)
        # None when this pulse produced no result (an input had no data on
        # this pulse, e.g. a lower-rate channel) -- see ProcObj.current_values.
        vals = self.procObj.current_values()
        return None if vals is None else vals[self.returnIndex]


def _cache_getter(getter, update_time=0.1):
    """Wrap a zero-arg getter so it's actually called at most once every
    *update_time* seconds -- repeated calls within that window reuse the
    previous result. ``update_time=0`` (or ``None``) disables caching and
    calls through every time.

    Exists for :func:`from_getter`: a real bs Stream can deliver events at
    the facility repetition rate, but the getter it's combined with (e.g. a
    Detector's ``get_current_value()``, often an EPICS get) is usually far
    slower-changing and not worth re-reading on every single pulse.
    """
    if not update_time:
        return getter
    state = {"t": None, "value": None}

    def wrapped():
        now = time.time()
        if state["t"] is None or (now - state["t"]) >= update_time:
            state["value"] = getter()
            state["t"] = now
        return state["value"]

    return wrapped


class GetterSource:
    """Wraps a plain zero-arg getter as a Stream source -- see
    :func:`from_getter`.

    Deliberately *not* an :class:`EventSource`/:class:`ProcSource`/
    :class:`FilteredEventSource`: it has no real bs channel to subscribe,
    so :func:`_collect_source_channels` (and so
    ``Stream.accumulate()``) correctly falls through to "nothing
    registerable" for it -- see that function's docstring. Its
    ``getEventData()`` just calls the (cached) getter every time it's
    asked, independent of pulse_id/eventWorker.event -- the wrapped value
    isn't pulse-synchronized data, it's read fresh (subject to the cache)
    whenever the combining ``ProcObj`` asks for it.
    """

    def __init__(self, getter, eventWorker, name=None, unit="a.u.", update_time=0.1):
        self._raw_getter = getter
        self._getter = _cache_getter(getter, update_time)
        self.eventWorker = eventWorker
        self.name = name or getattr(getter, "__qualname__", None) or repr(getter)
        self.unit = unit

    def getEventData(self):  # noqa: N802
        try:
            return self._getter()
        except Exception:
            return None


def _is_getter_like(obj):
    """Whether *obj* should be auto-wrapped via :func:`from_getter` when it
    shows up as a ``Stream`` arithmetic operand (see ``_wrapOperatorJoin``):
    a Detector-like object (anything with ``get_current_value()``, matching
    eco's ``Detector`` protocol) or a plain zero-arg callable (e.g. a bound
    ``get_current_value`` method used directly). Excludes anything already
    esc (a real ``Stream``/``ProcObj`` result -- handled normally) and
    plain numbers/arrays/strings, which must keep working as ordinary
    constants exactly as before.
    """
    if isesc(obj):
        return False
    if hasattr(obj, "get_current_value"):
        return True
    return callable(obj) and not isinstance(obj, type)


def from_getter(getter_or_detector, eventworker=None, name=None, unit="a.u.", update_time=0.1):
    """Wrap a plain getter or a Detector-like object as a live ``Stream``.

    Lets a non-streamed, "read current value on demand" object -- a plain
    zero-arg callable (e.g. ``obj.get_current_value``), or anything with a
    ``get_current_value()`` method (eco's ``Detector``/``Adjustable``
    protocol) -- participate in ordinary ``Stream`` arithmetic
    (``+ - * / // % ** & | ^``, comparisons) alongside real bs Streams.
    ``Stream``'s operators auto-wrap a bare getter/Detector operand through
    this function already (see ``_wrapOperatorJoin``), so
    ``some_stream + some_detector`` works directly without calling this by
    hand -- call it explicitly when you need to combine two non-Stream
    operands first (e.g. ``factor * from_getter(some_detector)``), or to
    pass a non-default *update_time*/*eventworker*/*name*.

    Not pulse-synchronized in itself -- see *update_time*.

    Parameters
    ----------
    getter_or_detector : callable or Detector-like
        A zero-arg callable, or an object with ``get_current_value()``.
    eventworker : EventWorker, optional
        Must be the same ``EventWorker`` as whatever real ``Stream`` this
        gets combined with (``ProcObj`` asserts all operands share one).
        Falls back to the module-level default (created on first use, see
        :func:`get_default_eventworker`), same as the short ``Stream``
        constructor.
    name, unit : str, optional
    update_time : float, default 0.1
        Minimum seconds between actual getter calls -- see
        :func:`_cache_getter`. ``0``/``None`` disables caching.

    Returns
    -------
    Stream
    """
    if eventworker is None:
        eventworker = get_default_eventworker()
    getter = getter_or_detector
    if not callable(getter_or_detector):
        get_current_value = getattr(getter_or_detector, "get_current_value", None)
        if get_current_value is None:
            raise TypeError(
                "from_getter() needs a zero-arg callable or a Detector-like "
                f"object with get_current_value(), got {type(getter_or_detector)}"
            )
        getter = get_current_value
        if name is None:
            name = getattr(getter_or_detector, "name", None)
    source = GetterSource(getter, eventworker, name=name, unit=unit, update_time=update_time)
    return Stream(source=source)


class FileSource:
    """Placeholder for indexed file sources."""
    pass


def check_channel_name(name):
    """Raise ValueError if *name* cannot be a transport channel: the
    synthetic display name of a computed Stream (arithmetic ``"(a / b)"``,
    a mask ``"i[pump_on]"``, an element ``"x[3]"``) -- those contain
    whitespace, brackets or parentheses, which real channel names don't."""
    if not isinstance(name, str) or not name or any(ch in name for ch in " \t\n()[]"):
        raise ValueError(
            f"{name!r} is not a channel name but (probably) the name of a computed "
            "Stream; subscribe the real channels it is built from instead -- "
            "stream.accumulate(True), or eventworker.subscribe(owner, *stream._channels())"
        )
    return name


def _collect_source_channels(source, seen=None):
    """Recursively collect the real, subscribable channel names a Source
    ultimately depends on.

    A plain :class:`EventSource`'s ``.name`` *is* a real channel. A
    :class:`FilteredEventSource` or :class:`ProcSource`'s ``.name`` is a
    synthetic display string (e.g. ``"i[pump_on]"`` or
    ``"SAR-CVME-TIFALL5:EvtSet[25]"``), not something the transport can
    subscribe to -- registering it as a channel would ask the dispatcher for
    a channel that doesn't exist. Those recurse into whatever real channel(s)
    actually feed them instead, so ``derived.accumulate(True)`` correctly
    subscribes every real channel the computation depends on, however deep.
    """
    if seen is None:
        seen = []
    if isinstance(source, EventSource):
        if source.name not in seen:
            seen.append(source.name)
    elif isinstance(source, FilteredEventSource):
        _collect_source_channels(source._inner, seen)
        _collect_source_channels(source._mask._source, seen)
    elif isinstance(source, ProcSource):
        proc = source.procObj
        for arg, is_esc in zip(proc.args, proc.args_is_esc):
            if is_esc:
                _collect_source_channels(arg._source, seen)
        for key, val in proc.kwargs.items():
            if proc.kwargs_is_esc.get(key):
                _collect_source_channels(val._source, seen)
    # FileSource / anything else: nothing registerable.
    return seen


# ---------------------------------------------------------------------------
# EventWorker — runs the bsread event loop in a background thread
# ---------------------------------------------------------------------------

class EventWorker:
    """Manages a background thread that drives bsread and calls registered callbacks.

    Parameters
    ----------
    eventHandler : EventHandler_SFEL or LocalEventHandler
        Handler that knows how to create the bsread Source context manager.
    make_default : bool
        If True, register this instance in the module globals so that
        EventSource() objects can find it without an explicit reference.
        Replaces any previously registered default (with a printed warning);
        Streams already bound to the old one stay on it. If no default has
        been registered, one is created on first use -- see
        :func:`get_default_eventworker`, the preferred way to obtain it.
    restart_mode : "make_before_break" or "break_before_make"
        How a channel-set change (see ``registerSource``/``removeSource``)
        replaces the underlying connection. ``"make_before_break"``
        (default) connects and warms up a replacement *before* tearing down
        the current one -- no gap in received events, and the old
        connection's teardown (which, for some handlers, is itself not
        perfectly clean -- e.g. a known ordering bug in psi-datahub's
        ``Bsread.close()``) happens only after the replacement is already
        serving. This briefly holds two live connections open at once
        (roughly the time to construct+enter the new one, typically well
        under a second) -- pass ``"break_before_make"`` to opt out of that
        entirely and go back to the old stop-then-start behavior (a real
        gap in received events, but never more than one connection open).
        Falls back to ``"break_before_make"`` automatically, per restart,
        if the current handler doesn't support ``.clone()`` (see
        ``_restart_make_before_break``) -- so this is safe to leave at the
        default even for a handler that doesn't support cloning yet.
    """

    def __init__(self, eventHandler=None, make_default=True, restart_mode="make_before_break"):
        if eventHandler is None:
            if _HAS_DATAHUB:
                eventHandler = DataHubEventHandler(backend="bsread")
            else:
                eventHandler = EventHandler_SFEL()
        self._eventHandler = eventHandler
        self.eventCallbacks = []
        self.sources = []
        self.event = None
        self._stop_event = threading.Event()
        self.loopThread = None
        self._lastTime = time.time()
        self.runningFrequency = 0.0
        self._last_event_keys = []       # channel names seen in the last event
        self._restart_timer = None
        self._restart_lock = threading.Lock()
        self._callback_failures = {}     # cb -> {"count", "last_log", "last_fail"}
        self.restart_mode = restart_mode
        self._pulse_id_stream = None     # lazily-created, cached -- see .pulse_id
        self._lab_time_stream = None     # lazily-created, cached -- see .lab_time
        # Channel subscriptions -- see subscribe()/unsubscribe().
        self._subs = {}                  # id(owner) -> (owner, set of channels)
        self._channel_refs = {}          # channel -> number of owners
        self._subs_lock = threading.Lock()
        self._legacy_owner = object()    # registerSource()/removeSource()
        # Restart / loop bookkeeping -- see stats(), wait_for_restart(), diagnose().
        self._restart_done = threading.Event()
        self._restart_done.set()
        self._stopped = False                     # set by stopEventLoop()
        self._generation = 0                      # bumped by reset(); see _restart_make_before_break
        self.reconnects = 0                       # connection losses handled by _serve
        self._last_pulse = {}                     # delay group -> last dispatched pulse id
        self.last_reconnect_time = None
        self._last_restart_time = None
        self._event_times = deque(maxlen=100)     # wall time of recent real events
        self._loop_times = deque(maxlen=100)      # callback-loop seconds per event
        self._recent_nonnull = deque(maxlen=100)  # per event: subscribed channels with data
        self._chan_last = {}                      # channel -> (pulse id, wall time) of last data
        self._last_slow_warning = 0.0
        self.stall_timeout = 15.0  # s without any real event before reconnecting; None disables
        # Channels the handler was constructed with stay subscribed.
        initial = [c for c in (getattr(eventHandler, "source_ids", None) or []) if c != "pulse_id"]
        if initial:
            self._subs[id(eventHandler)] = (eventHandler, set(initial))
            self._channel_refs.update({c: 1 for c in initial})

        if make_default:
            previous = globals().get("eventworker")
            if previous is not None and previous is not self:
                print(
                    "WARNING: replacing the existing default EventWorker -- Streams "
                    "already created stay on the old one (use get_default_eventworker() "
                    "to share it instead)."
                )
            globals()["eventworker"] = self
            print("EventWorker registered as module default.")

    def _needs_restart(self):
        """Return True if the handler needs a stop/restart when a source is added.

        Handlers that subscribe to explicit channel lists (e.g. bsread dispatcher)
        must be restarted so the new channel is included in the subscription.
        Handlers that receive all channels (local / multi-source) set
        ``_needs_restart_on_register = False`` to skip the expensive cycle.
        """
        return getattr(self._eventHandler, "_needs_restart_on_register", True)

    def _source_ids_snapshot(self):
        """``set`` of the handler's currently registered channel ids, or
        ``None`` if the handler doesn't expose ``source_ids`` in a
        comparable way (unknown handler type) -- see ``_changed``."""
        ids = getattr(self._eventHandler, "source_ids", None)
        return set(ids) if ids is not None else None

    def _changed(self, before):
        """Whether the handler's channel set actually differs from the
        ``before`` snapshot -- used to skip a restart entirely when a
        register/remove call was a no-op (e.g. re-registering an
        already-subscribed channel, or removing one a sibling Stream still
        needs). If the handler's channel set can't be introspected,
        conservatively assumes it changed (matches the old, unconditional
        behavior -- never a regression, just no new savings for that
        handler type)."""
        after = self._source_ids_snapshot()
        if before is None or after is None:
            return True
        return before != after

    # ------------------------------------------------------------------
    # Channel subscriptions (reference-counted per owner)
    # ------------------------------------------------------------------

    def subscribe(self, owner, *channels):
        """Subscribe *channels* on behalf of *owner* (any object, compared by
        identity). Idempotent per (owner, channel). The connection only
        changes when a channel gains its first owner -- see
        :meth:`unsubscribe`.

        Raises ValueError for a name that cannot be a channel: the display
        name of a computed Stream (``"(a / b)"``, ``"i[pump_on]"``), which
        the dispatcher would be asked for and refuse, again and again. Such
        a Stream is subscribed through its real channels:
        ``stream.accumulate(True)``, or ``subscribe(owner, *stream._channels())``."""
        for c in channels:
            check_channel_name(c)
        with self._subs_lock:
            held = self._subs.setdefault(id(owner), (owner, set()))[1]
            added = [c for c in channels if c not in held]
            held.update(added)
            first = [c for c in added if self._channel_refs.get(c, 0) == 0]
            for c in added:
                self._channel_refs[c] = self._channel_refs.get(c, 0) + 1
        self._apply_channels(add=first, ensure_running=True)

    def unsubscribe(self, owner, *channels):
        """Release *channels* (all channels *owner* holds, if none are
        given). A channel is only removed from the connection once no owner
        holds it any more -- so a Stream, plot or eco counter that stops
        never takes a channel away from another one still using it."""
        with self._subs_lock:
            entry = self._subs.get(id(owner))
            if entry is None:
                return
            held = entry[1]
            released = [c for c in (channels or list(held)) if c in held]
            held.difference_update(released)
            if not held:
                del self._subs[id(owner)]
            last = []
            for c in released:
                self._channel_refs[c] -= 1
                if self._channel_refs[c] == 0:
                    del self._channel_refs[c]
                    last.append(c)
        self._apply_channels(remove=last)

    @property
    def subscriptions(self):
        """``{channel: number of owners}`` -- for introspection."""
        with self._subs_lock:
            return dict(self._channel_refs)

    def _apply_channels(self, add=(), remove=(), ensure_running=False):
        """Push channel-set changes to the handler, restarting (debounced)
        only if its channel set actually changed. A subscribe (even a no-op
        one) also makes sure the event loop runs; a release never starts it."""
        before = self._source_ids_snapshot()
        for sid in add:
            self._eventHandler.register_source(sid)
        for sid in remove:
            self._eventHandler.remove_source(sid)
        running = self.loopThread is not None and self.loopThread.is_alive()
        if not running:
            if ensure_running:
                self.startEventLoop()  # connects with the current channel set
        elif (add or remove) and self._changed(before) and self._needs_restart():
            self._schedule_restart()   # debounced: batches rapid channel changes

    # Compatibility wrappers (eco calls these directly): one shared owner
    # token, so they never release a channel a Stream still holds.
    def registerSource(self, sourceID):  # noqa: N802
        self.subscribe(self._legacy_owner, sourceID)

    def removeSource(self, sourceID):  # noqa: N802
        self.unsubscribe(self._legacy_owner, sourceID)

    def registerSources(self, *sourceIDs):  # noqa: N802
        """Register several sources in one stop/start cycle (no extra debounce needed)."""
        self.subscribe(self._legacy_owner, *sourceIDs)

    def _schedule_restart(self, delay=0.15):
        """Cancel any pending restart timer and arm a new one (debounce)."""
        with self._restart_lock:
            self._restart_done.clear()
            if self._restart_timer is not None:
                self._restart_timer.cancel()
            self._restart_timer = threading.Timer(delay, self._do_restart)
            self._restart_timer.daemon = True
            self._restart_timer.start()

    def _do_restart(self):
        with self._restart_lock:
            self._restart_timer = None
            if self._stopped:  # stopEventLoop() won the race: stay stopped
                self._restart_done.set()
                return
        try:
            if self.restart_mode == "make_before_break":
                if self._restart_make_before_break():
                    return
                # Handler doesn't support .clone() -- fall back to the
                # always-available path.
            self._restart_break_before_make()
        finally:
            self._last_restart_time = time.time()
            with self._restart_lock:
                if self._restart_timer is None:  # no newer restart queued meanwhile
                    self._restart_done.set()

    def wait_for_restart(self, timeout=15.0):
        """Block until no channel-change restart is pending or running (at
        most *timeout* s). Returns whether it finished."""
        return self._restart_done.wait(timeout)

    def _restart_break_before_make(self):
        """Stop the current connection, then start a new one.

        Simple and always available (no requirements on the handler), but
        there is a real gap in received events between the two -- and the
        old connection's teardown (whatever that costs for this handler --
        see the ``restart_mode`` docstring) happens with nothing yet
        replacing it.
        """
        self.stopEventLoop()
        self.startEventLoop()

    def _restart_make_before_break(self, connect_timeout=10.0):
        """Connect a replacement connection *before* tearing down the
        current one, then hand over sequentially (never both dispatching
        events at once -- see ``_serve``'s ``active_event`` gate).

        Returns True once the replacement is serving. Returns False if
        make-before-break wasn't possible at all for this restart (no
        usable ``.clone()``), so the caller (``_do_restart``) falls back to
        running ``_restart_break_before_make`` itself.

        The replacement counts as ready when it delivered its first real
        event (a dispatcher stream is only requested and connected in the
        background after ``context_manager()`` returns, and typically
        needs a few seconds of alignment latency). If that takes longer
        than ``connect_timeout``, the handover happens anyway -- the new
        channel set is what was asked for, and a reconnect would not come
        up faster -- and ``_serve``'s own reconnect/stall handling applies.

        This does not, and cannot, avoid an exception a misbehaving
        handler's own teardown raises on the *old* connection (e.g. the
        known ordering bug in psi-datahub's ``Bsread.close()``, which
        destroys its zmq context before joining its own background thread)
        -- that happens on the old connection's own shutdown regardless of
        whether a replacement was already ready. What this buys: no gap in
        event reception up to the point the old connection is stopped (the
        residual gap, while the old connection's thread actually exits, is
        bounded by its shutdown latency -- typically its ``receive_timeout``
        -- rather than a full reconnect), and the old connection's teardown
        runs only after the replacement is already serving, not instead of
        it.
        """
        generation = self._generation
        old_handler = self._eventHandler
        clone_fn = getattr(old_handler, "clone", None)
        if clone_fn is None:
            return False
        try:
            new_handler = clone_fn()
        except Exception as exc:
            print(
                f"EventWorker: make-before-break clone() failed ({exc}); "
                "falling back to break-before-make for this restart."
            )
            return False

        for sid in list(getattr(old_handler, "source_ids", [])):
            new_handler.register_source(sid)

        new_stop_event = threading.Event()
        active_event = threading.Event()
        ready_event = threading.Event()

        new_thread = threading.Thread(
            target=self._serve,
            args=(new_handler, new_stop_event),
            kwargs=dict(active_event=active_event, ready_event=ready_event),
            daemon=True,
        )
        new_thread.start()

        if not getattr(new_handler, "source_ids", True):
            ready_event.set()  # no channels left: nothing to wait for
        if not ready_event.wait(timeout=connect_timeout):
            print(
                "EventWorker: replacement connection delivered no event within "
                f"{connect_timeout}s; switching to it anyway."
            )
        if self._stopped or self._generation != generation:
            # stopEventLoop() or reset() ran meanwhile: drop the replacement
            new_stop_event.set()
            return True

        # Swap references so any concurrent registerSource/removeSource call
        # targets the right (new) handler from here on.
        old_thread = self.loopThread
        old_stop_event = self._stop_event
        self._eventHandler = new_handler
        self._stop_event = new_stop_event
        self.loopThread = new_thread

        # Stop the old connection and wait for its thread to actually exit
        # BEFORE promoting the new one -- guarantees the two never dispatch
        # events at the same time (which could otherwise double-process an
        # overlapping pulse during the handover).
        old_stop_event.set()
        if old_thread is not None and old_thread.is_alive():
            old_thread.join(timeout=5.0)
        active_event.set()
        return True

    # Failures of one callback, each within _CALLBACK_FAILURE_WINDOW s of the
    # previous one, before it's auto-removed from eventCallbacks (equivalent
    # to that Stream calling accumulate(False)). Not "consecutive events":
    # a Stream on a lower-rate channel only runs (and fails) on that
    # channel's pulses, with harmless no-data events in between. A callback
    # that returns True (a Stream that actually appended data) starts the
    # count again, so occasional failures (one bad pulse in a hundred) never
    # add up to a removal.
    _CALLBACK_FAILURE_LIMIT = 20
    _CALLBACK_FAILURE_WINDOW = 10.0
    # Minimum seconds between repeated log lines for the *same* callback,
    # once it has already logged once.
    _CALLBACK_LOG_INTERVAL = 5.0

    @staticmethod
    def _callback_label(cb):
        """Best-effort human-readable label for a failing eventCallbacks entry."""
        owner = getattr(cb, "__self__", None)
        name = getattr(owner, "name", None)
        if name is not None:
            return repr(name)
        return repr(cb)

    def _handle_callback_error(self, cb, exc):
        """Log a callback exception, identified and rate-limited per-callback.

        Unbounded, unidentified ``print()`` spam here is what let a data-loss
        bug in a single Stream's callback hide as unreadable console noise
        instead of a diagnosable failure — see the escape.stream bug reports.
        """
        now = time.time()
        state = self._callback_failures.get(cb)
        if state is None or now - state["last_fail"] > self._CALLBACK_FAILURE_WINDOW:
            state = self._callback_failures[cb] = {"count": 0, "last_log": 0.0, "last_fail": now}
        state["count"] += 1
        state["last_fail"] = now
        label = self._callback_label(cb)
        if state["count"] == 1 or (now - state["last_log"]) >= self._CALLBACK_LOG_INTERVAL:
            print(
                f"EventWorker: callback for {label} failed "
                f"(x{state['count']} so far): {exc}"
            )
            state["last_log"] = now
        if state["count"] >= self._CALLBACK_FAILURE_LIMIT:
            print(
                f"EventWorker: callback for {label} failed "
                f"{state['count']} times -- removing it from "
                f"eventCallbacks (equivalent to that Stream's accumulate(False))."
            )
            try:
                self.eventCallbacks.remove(cb)
            except ValueError:
                pass
            self._callback_failures.pop(cb, None)
            # Also release that Stream's consumers and channels, which would
            # otherwise stay subscribed for nobody.
            owner = getattr(cb, "__self__", None)
            if isinstance(owner, Stream):
                owner._consumers.clear()
                owner._stopped_by_error = f"{type(exc).__name__}: {exc}"
                self.unsubscribe(owner)

    # ------------------------------------------------------------------
    # Loop statistics and diagnostics
    # ------------------------------------------------------------------

    def _record_event(self, now, loop_s):
        """Per-event bookkeeping for stats()/diagnose(): one dict pass over
        the subscribed channels."""
        self._event_times.append(now)
        self._loop_times.append(loop_s)
        eid = self.event.getEventId()
        present = set()
        for ch in list(self._channel_refs):
            try:
                val = self.event.getFromSource(ch)
            except Exception:
                val = None
            if val is not None:
                present.add(ch)
                self._chan_last[ch] = (eid, now)
        self._recent_nonnull.append(present)
        # Falling behind: the callbacks take about as long as the time
        # between events, so the handler's receive queue fills up and
        # eventually drops messages.
        n = len(self._event_times)
        if n >= 50 and now - self._last_slow_warning > 30.0:
            interval = (self._event_times[-1] - self._event_times[0]) / (n - 1)
            loop = sum(self._loop_times) / len(self._loop_times)
            if interval > 0 and loop > 0.8 * interval:
                self._last_slow_warning = now
                print(
                    f"EventWorker: callbacks take {loop * 1e3:.1f} ms per event "
                    f"(events every {interval * 1e3:.1f} ms, {len(self.eventCallbacks)} "
                    "callbacks) -- the event loop is falling behind and may drop data."
                )

    def stats(self):
        """Health of the event loop, as a dict: event rate, callback-loop
        time per event, number of callbacks, age of the last event, restart
        state and channel subscriptions."""
        now = time.time()
        times = list(self._event_times)
        loops = list(self._loop_times)
        rate = (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 0.0
        return {
            "loop_alive": bool(self.loopThread and self.loopThread.is_alive()),
            "rate_Hz": rate,
            "loop_ms_mean": 1e3 * sum(loops) / len(loops) if loops else None,
            "loop_ms_max": 1e3 * max(loops) if loops else None,
            "n_callbacks": len(self.eventCallbacks),
            "last_event_age_s": now - times[-1] if times else None,
            "last_pulse_id": self.event.getEventId() if self.event is not None else None,
            "restart_pending": not self._restart_done.is_set(),
            "reconnects": self.reconnects,
            "last_restart_age_s": now - self._last_restart_time if self._last_restart_time else None,
            "subscriptions": self.subscriptions,
        }

    def diagnose(self, channels=()):
        """Human-readable summary of :meth:`stats` plus, for each of
        *channels*, whether it is subscribed and how often it had data in
        the recent events -- used in Stream timeout messages."""
        st = self.stats()
        lines = []
        if not st["loop_alive"]:
            lines.append("event loop: NOT running")
        elif st["last_event_age_s"] is None:
            lines.append("event loop: alive, no event received yet")
        else:
            lines.append(
                f"event loop: alive, last event {st['last_event_age_s']:.2f} s ago "
                f"(pulse {st['last_pulse_id']}), {st['rate_Hz']:.0f} Hz, "
                f"{st['n_callbacks']} callbacks, loop {st['loop_ms_mean']:.1f} ms/event"
            )
        if st["restart_pending"]:
            lines.append("restart: pending or in progress")
        elif st["last_restart_age_s"] is not None:
            lines.append(f"restart: finished {st['last_restart_age_s']:.1f} s ago")
        refused = sorted(getattr(self._eventHandler, "refused", ()) or ())
        if refused:
            lines.append("refused by the dispatcher (not a channel it knows), left out: " + ", ".join(refused))
        groups = getattr(self._eventHandler, "groups", None)
        if groups and len(groups) > 1:
            lines.append("dispatcher connections by delay: " + "; ".join(
                f"[{', '.join(chs)}]" + (f" {d:.1f} s" if d is not None else "") for chs, d in groups))
            # Whether a late connection's events really are carrying the
            # prompt channels' values for the same pulse. Without this, a
            # miss is indistinguishable downstream from "nothing arrived",
            # and a combined Stream that produces nothing cannot be told
            # apart from one whose channels are simply quiet.
            align = getattr(self._eventHandler, "alignment_report", None)
            if callable(align):
                try:
                    for line in align() or ():
                        lines.append("  " + line)
                except Exception:  # diagnostics must never raise
                    pass
        recent = list(self._recent_nonnull)
        now = time.time()
        for ch in channels:
            if ch in ("pulse_id", "lab_time"):
                continue
            if ch not in st["subscriptions"]:
                lines.append(f"{ch}: not subscribed")
                continue
            if ch in refused:
                lines.append(f"{ch}: refused by the dispatcher")
                continue
            n = sum(ch in r for r in recent)
            last = self._chan_last.get(ch)
            seen = f", last data {now - last[1]:.1f} s ago (pulse {last[0]})" if last else ", never had data"
            lines.append(f"{ch}: data in {n} of the last {len(recent)} events{seen}")
        return "\n".join("  " + line for line in lines)

    # A pulse id this far below the last one is a restarted sender (e.g. a
    # local TestStream starting at 1 again), not a repeat.
    _PULSE_RESET = 20000

    def _is_new_pulse(self, event, eid):
        """Dispatch each pulse once, in order, per delay group: after a
        restart, a replacement connection the dispatcher holds back (a
        slower channel in the request) starts with pulses already
        dispatched by the old one."""
        group = getattr(event, "group", 0)
        last = self._last_pulse.get(group)
        if last is not None and eid <= last and last - eid < self._PULSE_RESET:
            return False
        self._last_pulse[group] = eid
        return True

    def eventLoop(self):  # noqa: N802
        self._serve(self._eventHandler, self._stop_event)

    def _serve(self, eventHandler, stop_event, active_event=None, ready_event=None):
        """Connect *eventHandler* and dispatch events until *stop_event* is
        set. This is ``eventLoop``'s actual implementation, generalized so
        ``_restart_make_before_break`` can run a second, independent one
        concurrently against a *different* handler/stop_event while the
        primary loop (``self._eventHandler``/``self._stop_event``) keeps
        running unaffected.

        *active_event*, when given, starts this loop in "warm-up" mode: it
        connects and, the moment the connection is live, sets *ready_event*
        (if given) -- but does not touch ``self.event``/``self.eventCallbacks``
        dispatch until *active_event* is set by the caller. Once set, it
        stays set (dispatch is permanent from then on, including across any
        later reconnect within this same call) -- this is what lets a
        replacement connection be verified live *before* the old one is
        torn down, without the two ever dispatching events at the same time
        (which would double-process an overlapping pulse). When
        *active_event* is ``None`` (the normal primary-loop case, via
        ``eventLoop``), this gate is skipped entirely and behavior is
        identical to before this method existed.

        *ready_event* is set on the first real event (non-None event id),
        not on entering the context: for a dispatcher stream, the request
        and connect only happen in the background after that. The caller
        bounds the wait (see ``_restart_make_before_break``), so a quiet
        channel can't hang a restart.

        If no real event arrives for ``self.stall_timeout`` seconds while
        channels are subscribed (with ``incomplete: fill-null`` every pulse
        is an event, so this means the connection is dead -- e.g. the
        datahub receive thread ended), the connection is re-established,
        with the same back-off as after an error.
        """
        backoff = 1.0
        while not stop_event.is_set():
            try:
                ctx = eventHandler.context_manager()
                with ctx as s:
                    last_real = time.time()
                    while not stop_event.is_set():
                        if active_event is not None and not active_event.is_set():
                            # Still warming up: stay connected (keeps the
                            # subscription alive and ready) but don't touch
                            # shared state or dispatch callbacks yet.
                            if s.get_event().getEventId() is not None and ready_event is not None:
                                ready_event.set()
                            time.sleep(0.001)
                            continue
                        event = s.get_event()
                        if stop_event.is_set():
                            # Stopped (or abandoned by reset()) while blocked
                            # in get_event(): don't dispatch, another loop may
                            # already be running.
                            break
                        self.event = event
                        now = time.time()
                        dt = now - self._lastTime
                        if dt > 0:
                            self.runningFrequency = 1.0 / dt
                        self._lastTime = now
                        eid = self.event.getEventId()
                        if eid is not None:
                            last_real = now
                            backoff = 1.0  # reset once data actually flows
                            if ready_event is not None:
                                ready_event.set()
                            if not self._is_new_pulse(self.event, eid):
                                time.sleep(0.001)
                                continue
                            keys = self.event.get_channel_names()
                            if keys:
                                self._last_event_keys = keys
                            t0 = time.perf_counter()
                            for cb in list(self.eventCallbacks):
                                try:
                                    if cb() is True and self._callback_failures:
                                        self._callback_failures.pop(cb, None)
                                except Exception as exc:
                                    self._handle_callback_error(cb, exc)
                            self._record_event(now, time.perf_counter() - t0)
                        elif (
                            self.stall_timeout
                            # real channels requested (not only ones the dispatcher refused)
                            and set(getattr(eventHandler, "source_ids", None) or ())
                            - set(getattr(eventHandler, "refused", None) or ())
                            and now - last_real > self.stall_timeout
                        ):
                            raise RuntimeError(f"no events for {now - last_real:.0f} s")
                        time.sleep(0.001)
            except Exception as exc:
                if stop_event.is_set():
                    break
                self.reconnects += 1
                self.last_reconnect_time = time.time()
                print(f"EventWorker reconnecting in {backoff:.0f}s (error: {exc})")
                stop_event.wait(timeout=backoff)
                backoff = min(backoff * 2, 30.0)

    def startEventLoop(self):  # noqa: N802
        self._stopped = False
        self._stop_event.clear()
        self.loopThread = threading.Thread(target=self.eventLoop, daemon=True)
        self.loopThread.start()

    def stopEventLoop(self):  # noqa: N802
        # Cancel a pending channel-change restart, which would otherwise
        # start the loop again right after this stop (e.g. after the last
        # Stream's accumulate(False) just before stopping).
        with self._restart_lock:
            self._stopped = True
            if self._restart_timer is not None:
                self._restart_timer.cancel()
                self._restart_timer = None
            self._restart_done.set()
        self._stop_event.set()
        if self.loopThread is not None and self.loopThread.is_alive():
            self.loopThread.join(timeout=5.0)

    def reset(self, hard=False):
        """Restart this worker's connection and event loop, in place.

        For when live data has stopped and nothing recovers on its own.
        The worker object stays the same, so every existing Stream (which
        holds a reference to it), the accumulating callbacks and the
        subscribed channels stay valid; only the connection and the loop
        thread are new.

        ``hard=False`` cancels a pending restart, stops the loop and starts
        a fresh one, which reconnects with the current channels.
        ``hard=True`` is for a worker whose internals may be stuck: it does
        not wait for the restart lock (a hung restart may hold it forever)
        but replaces it, waits only briefly for the old loop thread, and
        replaces the handler by ``handler.clone()`` with the same channels.
        A loop thread that doesn't stop in time is abandoned: it exits as
        soon as it unblocks, without dispatching anything.

        Safe to call from any thread, while the loop runs, and repeatedly.
        """
        self._generation += 1  # an in-flight make-before-break restart drops its result
        timer = self._restart_timer  # cancel without the lock: it may be held
        if timer is not None:
            timer.cancel()
        self._restart_timer = None
        if hard:
            self._restart_lock = threading.Lock()

        old_thread, old_stop = self.loopThread, self._stop_event
        old_stop.set()
        if old_thread is not None and old_thread.is_alive() and old_thread is not threading.current_thread():
            old_thread.join(timeout=1.0 if hard else 5.0)
        abandoned = old_thread is not None and old_thread.is_alive()
        # A new stop event for the new loop: an abandoned thread keeps
        # watching the old one, which stays set.
        self._stop_event = threading.Event()
        self.loopThread = None

        if hard:
            old_handler = self._eventHandler
            clone_fn = getattr(old_handler, "clone", None)
            if clone_fn is not None:
                try:
                    new_handler = clone_fn()
                    for sid in list(getattr(old_handler, "source_ids", [])):
                        new_handler.register_source(sid)
                    self._eventHandler = new_handler
                except Exception as exc:
                    print(f"EventWorker.reset: clone() failed ({exc}); keeping the handler.")
            self.runningFrequency = 0.0
            self._last_event_keys = []
            self.event = None

        self._callback_failures.clear()
        self._restart_done.set()
        self.startEventLoop()
        n_sources = len(getattr(self._eventHandler, "source_ids", None) or [])
        print(
            f"EventWorker {'hard ' if hard else ''}reset: new event loop"
            f"{', new handler' if hard else ''}{', old loop thread abandoned' if abandoned else ''}; "
            f"kept {n_sources} channels and {len(self.eventCallbacks)} callbacks."
        )

    # ------------------------------------------------------------------
    # pulse_id / lab_time -- always-available pseudo-channels
    # ------------------------------------------------------------------
    #
    # Every bsread/datahub event already carries a pulse ID and a wall-clock
    # timestamp regardless of which real channels were requested -- see
    # EventSource.getEventData() -> Event_SFEL.getFromSource()/DataHubEvent.
    # getFromSource(), which special-case "pulse_id"/"lab_time". These
    # properties just save typing Stream('pulse_id', ew) by hand and, more
    # importantly, cache the result per EventWorker so repeated use (e.g. as
    # plot_corr()'s default x-axis) shares one Stream/accumulation rather
    # than creating a new one -- and duplicating it does not need a separate
    # accumulate(True): both pseudo-channels ride along with any other
    # channel already being received, no dispatcher subscription needed.

    @property
    def pulse_id(self):
        """Cached live Stream of each event's integer pulse ID."""
        if self._pulse_id_stream is None:
            self._pulse_id_stream = Stream("pulse_id", self)
        return self._pulse_id_stream

    @property
    def lab_time(self):
        """Cached live Stream of each event's wall-clock time (seconds since epoch)."""
        if self._lab_time_stream is None:
            self._lab_time_stream = Stream("lab_time", self)
        return self._lab_time_stream



_default_lock = threading.Lock()


def _peek_default_eventworker():
    """The registered default EventWorker, or None. Never creates one."""
    return globals().get("eventworker")


def reset_default_eventworker(hard=False):
    """Reset the module-default EventWorker in place (see
    :meth:`EventWorker.reset`) and return it. Never creates one: without a
    default worker, prints a note and returns None."""
    ew = _peek_default_eventworker()
    if ew is None:
        print("no default EventWorker")
        return None
    ew.reset(hard=hard)
    return ew


def get_default_eventworker():
    """Return the module-default EventWorker, creating and registering one
    (``EventWorker(make_default=True)``, default handler) on first use.

    Thread-safe: concurrent first calls yield exactly one worker. Creating it
    is offline -- no thread is started and no connection opened until a
    channel is registered (e.g. by ``Stream.accumulate()``).
    """
    ew = globals().get("eventworker")
    if ew is None:
        with _default_lock:
            ew = globals().get("eventworker")  # re-check under the lock
            if ew is None:
                ew = EventWorker(make_default=True)  # sets globals()["eventworker"]
    return ew

# ---------------------------------------------------------------------------
# StreamBinning — returned by Stream.digitize(), applied via .categorize()
# ---------------------------------------------------------------------------

class StreamBinning:
    """Binning template created by ``Stream.digitize(bins)``.

    Mirrors ``Array.digitize()`` in the static escape API.  Call
    ``.categorize(other_stream)`` to create a new Stream whose data is
    accumulated in the defined bins.

    Example
    -------
    ratio_vs_t = t.digitize(np.linspace(-2, 2, 41)).categorize(i / i0)
    ratio_vs_t.accumulate(True)
    ratio_vs_t.plot_med()
    """

    def __init__(self, key_stream, bins):
        self.key_stream = key_stream
        # The bin edges are a Param (created from plain edges): changing it
        # re-bins from the next pulse on, discarding what was accumulated
        # under the old bins. Pass your own Param to share/tune it.
        self.bins_param = bins if isinstance(bins, Param) else Param(
            np.asarray(bins, dtype=float), f"{key_stream.name} bins"
        )

    @property
    def bins(self):
        """Current bin edges (array)."""
        return np.asarray(self.bins_param.value, dtype=float)

    def categorize(self, target_stream):
        """Return a new Stream: *target_stream*'s data accumulated per bin.

        Each incoming event for *target_stream* is assigned to a bin based on
        the current value of the key stream (the one ``.digitize()`` was called
        on).

        Parameters
        ----------
        target_stream : Stream

        Returns
        -------
        Stream
        """
        scan = digitizeScan(self.key_stream, self.bins_param)
        result = Stream(source=target_stream._source, scan=scan)
        # `result._source is target_stream._source` (identical object -- the
        # data is untouched, only the scan grouping differs), so a graph walk
        # based on `_source` alone would silently treat `result` as if it
        # independently recomputed target_stream's whole upstream chain,
        # rather than as "target_stream's data, regrouped by key_stream/bins".
        # `_graph_parent` records that relationship explicitly; see
        # escape.stream.graph.build_graph(), which treats its presence as
        # authoritative over the (otherwise misleading, in this one case)
        # `_source`-based node it would build by default.
        result._graph_parent = (
            "categorize",
            {"data": target_stream, "key": self.key_stream, "bins": self.bins_param},
        )
        return result

    def __repr__(self):
        bins = self.bins
        return (
            f"StreamBinning(key={self.key_stream.name!r}, "
            f"n_bins={len(bins)-1}, "
            f"range=[{bins[0]:.3g}, {bins[-1]:.3g}])"
        )


# ---------------------------------------------------------------------------
# Running (windowed, live) statistics -- Stream.running_mean() et al.
# ---------------------------------------------------------------------------

def _broadcast_weight(w, vals):
    """Reshape a per-event scalar weight vector (N,) to broadcast against
    per-event *array*-valued samples of shape (N, *event_shape)."""
    if vals.ndim > 1:
        return w.reshape((-1,) + (1,) * (vals.ndim - 1))
    return w


def _weighted_mean(vals, w, skipnan=False):
    """vals: (N, *event_shape); w: (N,). Returns an array of shape event_shape
    (or a scalar when event_shape is ()) -- reduces along axis 0 only, so this
    works the same whether each sample is a scalar or an array."""
    w_eff = np.broadcast_to(_broadcast_weight(w, vals), vals.shape).astype(float)
    if skipnan:
        # A NaN weight is just as invalid as a NaN value -- if only vals were
        # masked, w_eff would still carry the NaN weight into the sum below
        # (nan * True == nan), silently poisoning the whole reduction.
        valid = ~np.isnan(vals) & ~np.isnan(w_eff)
        w_eff = np.where(valid, w_eff, 0.0)
        vals = np.where(valid, vals, 0.0)
    wsum = np.sum(w_eff, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.sum(w_eff * vals, axis=0) / wsum
    return np.where(wsum > 0, out, np.nan)


def _weighted_std(vals, w, skipnan=False):
    w_eff = np.broadcast_to(_broadcast_weight(w, vals), vals.shape).astype(float)
    if skipnan:
        valid = ~np.isnan(vals) & ~np.isnan(w_eff)
        w_eff = np.where(valid, w_eff, 0.0)
        vals = np.where(valid, vals, 0.0)
    wsum = np.sum(w_eff, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.sum(w_eff * vals, axis=0) / wsum
        var = np.sum(w_eff * (vals - mean) ** 2, axis=0) / wsum
    return np.where(wsum > 0, np.sqrt(var), np.nan)


def _weighted_median(vals, w, skipnan=False):
    """Weighted median via cumulative-weight crossing of the 50% mark, computed
    independently per element position when vals is array-valued (axis 0 is
    the event/window axis; any trailing axes are the per-event array shape).

    Not interpolated (picks the crossing sample itself) -- a simple, standard
    enough definition for a live monitoring statistic; exact tie-breaking
    conventions vary across "weighted median" definitions in the literature.
    """
    w_eff = np.broadcast_to(_broadcast_weight(w, vals), vals.shape).astype(float)
    if skipnan:
        valid = ~np.isnan(vals) & ~np.isnan(w_eff)
        w_eff = np.where(valid, w_eff, 0.0)
        vals = np.where(valid, vals, np.inf)  # sort invalid entries to the end per position
    order = np.argsort(vals, axis=0)
    v_sorted = np.take_along_axis(vals, order, axis=0)
    w_sorted = np.take_along_axis(w_eff, order, axis=0)
    cw = np.cumsum(w_sorted, axis=0)
    total = cw[-1]
    with np.errstate(invalid="ignore"):
        idx = np.sum(cw < total / 2.0, axis=0)
    idx = np.clip(idx, 0, vals.shape[0] - 1)
    out = np.take_along_axis(v_sorted, np.expand_dims(np.asarray(idx), axis=0), axis=0)[0]
    return np.where(total > 0, out, np.nan)


class _RunningStat:
    """Stateful callable behind Stream.running_mean()/running_std()/etc.

    Holds its own bounded buffer of the last up to *N_acc* (value[, weight])
    pairs, recomputing the requested statistic on every call -- one call per
    real event, via wrapFunc_singleOutput/ProcObj's per-pulse-ID dedup. Unlike
    a plain deque(maxlen=...), the window is *not* fixed at construction: the
    owning Stream's writable ``.N_acc`` attribute is read fresh on every call,
    so it can be changed at any time (grown or shrunk) without recreating
    anything or losing already-buffered samples -- see Stream.running_mean().
    """

    _UNWEIGHTED_FUNCS = {
        "mean": (np.mean, np.nanmean),
        "std": (np.std, np.nanstd),
        "median": (np.median, np.nanmedian),
    }

    def __init__(self, stat, skipnan=False):
        self.stat = stat
        self.skipnan = skipnan
        self.owner = None  # wired up after the result Stream is created
        self._values = deque()
        self._weights = deque()

    def __call__(self, value, weight=None):
        # Same reasoning as DataManager.append()'s shape guard: a channel's
        # per-event shape can change mid-run (e.g. a detector ROI count
        # reconfigured), and _compute()'s np.asarray(self._values) raises an
        # inhomogeneous-shape ValueError once both shapes are in the window.
        # Drop the stale window and start fresh from this event instead.
        if self._values and np.shape(value) != np.shape(self._values[-1]):
            self._values.clear()
            self._weights.clear()
        self._values.append(value)
        if weight is not None:
            self._weights.append(weight)
        n_acc = max(int(self.owner.N_acc), 1) if self.owner is not None else len(self._values)
        while len(self._values) > n_acc:
            self._values.popleft()
        while len(self._weights) > n_acc:
            self._weights.popleft()
        return self._compute()

    def _compute(self):
        # vals: (N, *event_shape) -- N is the current window length, event_shape
        # is whatever shape each individual sample has (empty for a scalar
        # channel, e.g. (256,) for an array-valued one like an EvtSet or a
        # waveform). Every reduction below is explicitly axis=0 so only the
        # window/event axis collapses -- an array-valued channel's running
        # mean/std/median/mad is itself an array of that same shape, not a
        # single number.
        vals = np.asarray(self._values, dtype=float)
        w = np.asarray(self._weights, dtype=float) if self._weights else None

        if self.stat == "mad":
            if w is None:
                med_func = np.nanmedian if self.skipnan else np.median
                med = med_func(vals, axis=0)
                return med_func(np.abs(vals - med), axis=0)
            med = _weighted_median(vals, w, skipnan=self.skipnan)
            return _weighted_median(np.abs(vals - med), w, skipnan=self.skipnan)

        if w is None:
            plain, nan = self._UNWEIGHTED_FUNCS[self.stat]
            func = nan if self.skipnan else plain
            return func(vals, axis=0)

        if self.stat == "mean":
            return _weighted_mean(vals, w, skipnan=self.skipnan)
        if self.stat == "std":
            return _weighted_std(vals, w, skipnan=self.skipnan)
        return _weighted_median(vals, w, skipnan=self.skipnan)

    def _graph_label(self):
        """Human-readable op label for escape.stream.graph.build_graph().

        `N_acc` lives on the *result* Stream (``self.owner``), not as a
        ProcObj arg/kwarg -- deliberately, so it stays live-tunable without
        rebuilding anything (see running_mean's docstring). That means it is
        invisible to a walk over ProcObj.args/kwargs; this hook is read by
        the graph walker instead, at build time, so the label always shows
        the *current* window size rather than a stale snapshot.
        """
        label = ("nan" if self.skipnan else "") + self.stat
        n_acc = self.owner.N_acc if self.owner is not None else "?"
        return f"running_{label}(N_acc={n_acc})"


# ---------------------------------------------------------------------------
# Stream — main user-facing data object
# ---------------------------------------------------------------------------

class Stream:
    """Live accumulator for a single data channel.

    Mirrors ``escape.Array`` for interactive streaming analysis.

    Parameters
    ----------
    name_or_source : str or EventSource / ProcSource
        Channel name (string, preferred) or a pre-built source object
        (backward-compatible long form).
    eventworker : EventWorker, optional
        Used when *name_or_source* is a string.  Falls back to the module-
        level default EventWorker, created on first use if none is registered
        yet (see :func:`get_default_eventworker`).
    unit : str
        Physical unit used in plot axis labels.
    source : EventSource | ProcSource, keyword-only
        Used by internal code that already has a source object.
    dataManager : DataManager, optional, keyword-only
    scan : Scan, optional, keyword-only
        Scan definition; default is a no-scan (single step).

    Examples
    --------
    Short constructor (preferred)::

        ew = EventWorker(LocalEventHandler())
        i0   = Stream('i0',      ew, unit='counts')
        i    = Stream('i',       ew, unit='counts')
        t    = Stream('t',       ew, unit='ps')
        pump = Stream('pump_on', ew)

    Filtering (mirrors ``Array[bool_mask]``)::

        i_on  = i[pump]     # pump-on events only
        i_off = i[~pump]    # pump-off events  (~pump is logical NOT)

    Arithmetic → new derived Stream::

        ratio = i / i0      # per-shot ratio; fully live

    Binning by another channel (mirrors ``Array.digitize().categorize()``)::

        bins = np.linspace(-2, 2, 41)
        ratio_vs_t = t.digitize(bins).categorize(ratio)
        ratio_vs_t.accumulate(True)
        ratio_vs_t.plot_med()   # live median per delay bin

    Backward-compatible long form still works::

        i0 = Stream(source=EventSource('i0', ew, unit='counts'))
    """

    _isesc = True  # sentinel used by isesc() / ProcObj

    def __init__(
        self,
        name_or_source=None,
        eventworker=None,
        unit="a.u.",
        *,
        source=None,
        dataManager=None,
        scan=None,
        maxlen=None,
    ):
        # Short form: Stream('channel', ew, unit='...')
        if isinstance(name_or_source, str):
            if eventworker is None:
                eventworker = get_default_eventworker()
            source = EventSource(name_or_source, eventworker, unit=unit)
        # Legacy / internal: first positional arg is already a source object
        elif name_or_source is not None and source is None:
            source = name_or_source

        if scan is None:
            scan = Scan()
        self._source = source
        self.unit = source.unit
        self.name = source.name
        self.scan = scan
        if dataManager is None:
            dataManager = DataManager(scan=scan) if maxlen is None else DataManager(scan=scan, maxlen=maxlen)
        elif maxlen is not None:
            dataManager.maxlen = maxlen
        self._dataManager = dataManager
        self.data = self._dataManager.data
        self.eventIds = self._dataManager.eventIds
        self._lastEventId = None
        self._consumers = {}             # id(owner) -> owner, see accumulate()
        self._derived_cache = {}         # see _cached_derived()
        self._stopped_by_error = None    # set when its callback was auto-removed
        self._group_cache = (None, 0)    # see _event_group()
        self._group_follow = None        # Stream whose delay group this one uses

    # ------------------------------------------------------------------
    # Alternate constructors
    # ------------------------------------------------------------------

    @classmethod
    def from_dispatcher(cls, channel_name, eventworker=None, unit="a.u."):
        """Explicit-name spelling of the short constructor, ``Stream(channel_name, ew)``.

        A named channel is *already* dispatcher-sourced whenever *eventworker*
        uses a dispatcher-backed handler (``EventHandler_SFEL``,
        ``DataHubEventHandler``) -- this classmethod adds no new behavior,
        it exists for symmetry with :meth:`from_tcp` so example code can say
        which kind of source it means without the reader having to know
        which handler *eventworker* was built with.

        Parameters
        ----------
        channel_name : str
        eventworker : EventWorker, optional
            Falls back to the module-level default (created on first use),
            same as the short constructor.
        unit : str
        """
        return cls(channel_name, eventworker, unit=unit)

    @classmethod
    def from_tcp(cls, address, field, unit="a.u.", mode="SUB"):
        """Read one field of a raw ``tcp://host:port`` bsread stream as a Stream.

        For a source that isn't a dispatcher channel *name* at all -- most
        notably a cam_server pipeline's output (``ratio.to_pipeline_server(...)``
        returns exactly such an address) -- rather than a named channel the
        dispatcher can resolve. Opens its **own** dedicated
        :class:`EventWorker`/background thread pointed at that one address
        (``make_default=False`` -- it must not replace whatever default
        EventWorker the rest of your session is using for dispatcher
        channels); calling this more than once for the same address opens a
        separate connection each time rather than sharing one.

        Parameters
        ----------
        address : str
            ``"tcp://host:port"`` (or ``"host:port"``), e.g. the
            *stream_address* returned by ``to_pipeline_server()`` or
            ``cam_server.PipelineClient.create_instance_from_config``.
        field : str
            Which key of the stream's (possibly multi-field) message to read
            -- e.g. the *name*/*output_name* a ``to_pipeline_server()`` call
            published under. A pipeline publishing several fields needs one
            ``from_tcp(address, field=...)`` call per field; they'll share
            nothing (see above) unless you pass the same *eventworker*
            explicitly to each -- pass ``eventworker=`` (positional slot
            after *unit* isn't exposed; construct once via
            ``DirectStreamEventHandler`` and reuse it, or accept one
            connection per field for simplicity).
        unit : str
        mode : str
            ``"SUB"`` (default) for a PUB-publishing sender -- correct for a
            cam_server pipeline output. ``"PULL"`` for a PUSH-publishing one.

        Examples
        --------
        ::

            instance_id, stream_address = ratio.to_pipeline_server("test_htlemke_ratio")
            result = Stream.from_tcp(stream_address, "test_htlemke_ratio")
            result.plot()   # or .accumulate(True), like any other Stream

        See Also
        --------
        DirectStreamEventHandler : the handler this builds on
            (``escape.stream.es_wrappers``).
        """
        from .es_wrappers import DirectStreamEventHandler

        addr = address.split("//")[-1]  # strip an optional "tcp://" prefix
        host, port = addr.rsplit(":", 1)
        ew = EventWorker(DirectStreamEventHandler(host, port, mode=mode), make_default=False)
        return cls(field, ew, unit=unit)

    # ------------------------------------------------------------------
    # Data access
    # ------------------------------------------------------------------

    def shape(self):
        return self._dataManager._getDataShape()

    def lens(self):
        """Samples currently retained per scan step (see DataManager.lens)."""
        return self._dataManager.lens()

    def counts(self):
        """True, uncapped event count per scan step (see DataManager.counts)."""
        return self._dataManager.counts()

    @property
    def maxlen(self):
        """Max. samples retained per scan step (rolling window, default 1000).

        Writable at any time, also while accumulating -- see
        DataManager.maxlen. Window-based consumers (``plot_hist``/``plot_corr``
        ``N_acc``, ``plot`` ``n_history``, ``plot_corr`` ``Npoints``) grow it
        automatically so they're never silently capped below what they ask for.
        Only this Stream is affected; every Stream has its own buffer.
        """
        return self._dataManager.maxlen

    @maxlen.setter
    def maxlen(self, value):
        self._dataManager.maxlen = value

    def ensure_maxlen(self, n):
        """Grow ``maxlen`` to at least *n* (never shrinks)."""
        self._dataManager.ensure_maxlen(n)

    def __len__(self):
        return len(self._dataManager)

    def _getEventDataRaw(self):
        return self._source.getEventData()

    def _getEventData(self):
        if self.scan._isValid():
            return self._getEventDataRaw()
        return None

    def _appendEventData(self):
        event = self._source.eventWorker.event
        eventId = event.getEventId()
        if eventId is None or eventId == self._lastEventId:
            return
        if getattr(event, "group", 0) != self._event_group():
            return  # another delay group's event (see _event_group)
        data = self._getEventData()
        if data is not None:
            self._dataManager.append(data, eventId)
        self._lastEventId = eventId
        # True for real data: the EventWorker then resets this callback's failure count
        return data is not None

    def _update(self):
        self._appendEventData()

    # ------------------------------------------------------------------
    # Accumulation control
    # ------------------------------------------------------------------

    def accumulate(self, do_accumulate=None, owner=None):
        """Start or stop accumulation.  Toggle with no argument.

        For a derived Stream (arithmetic, :meth:`filter`/``[mask]``,
        :meth:`element`/``[i]``, :meth:`categorize`, ...) this transparently
        subscribes every *real* channel the computation ultimately depends
        on -- there is no need to separately ``accumulate(True)`` a mask
        stream or an upstream operand just so a derived Stream built from it
        receives data.

        Accumulation is held per consumer: *owner* (a plot, a context, ...;
        default: this Stream itself, i.e. the user) is added on ``True`` and
        released on ``False``, and the Stream keeps accumulating while any
        consumer is left -- closing one plot does not stop another one on
        the same Stream. ``accumulate(False)`` without *owner* releases all
        consumers. Channel subscriptions are reference-counted by the
        EventWorker, so stopping never unsubscribes a channel that another
        Stream still needs.
        """
        if do_accumulate is None:
            do_accumulate = not self._is_accumulating()
            print(f"Toggling accumulation {'ON' if do_accumulate else 'OFF'} for {self.name!r}")

        ew = self._source.eventWorker
        key = self if owner is None else owner
        if do_accumulate:
            self._stopped_by_error = None
            self._consumers[id(key)] = key
            ew.subscribe(self, *self._channels())
            if self._appendEventData not in ew.eventCallbacks:
                ew.eventCallbacks.append(self._appendEventData)
        else:
            if owner is None:
                self._consumers.clear()
            else:
                self._consumers.pop(id(owner), None)
            if not self._consumers:
                try:
                    ew.eventCallbacks.remove(self._appendEventData)
                except ValueError:
                    pass
                ew.unsubscribe(self)

    def _channels(self):
        """Every real channel this Stream needs: its data's, and those of
        its scan parameters (e.g. the key of ``key.digitize(b).categorize(x)``)."""
        channels = _collect_source_channels(self._source)
        for par in self.scan._parameters or []:
            if hasattr(par, "_source"):  # a Stream, not e.g. a step-index source
                _collect_source_channels(par._source, channels)
        return channels

    def _event_group(self):
        """Delay group whose events this Stream processes: the latest of
        the groups delivering its channels (DataHubEventHandler splits late
        channels into their own dispatcher connections). Such an event also
        carries the earlier groups' values for that pulse. 0 for handlers
        without delay groups."""
        if self._group_follow is not None:
            return self._group_follow._event_group()
        ew = self._source.eventWorker
        handler = getattr(ew, "_eventHandler", None)
        version = getattr(handler, "group_version", None)
        if version is None:
            return 0
        key = (id(handler), version)
        if self._group_cache[0] != key:
            group = max((handler.group_of(c) for c in self._channels()), default=0)
            self._group_cache = (key, group)
        return self._group_cache[1]

    @property
    def consumers(self):
        """Who currently keeps this Stream accumulating (plots, contexts,
        or the Stream itself for a plain ``accumulate(True)``)."""
        return list(self._consumers.values())

    def _is_accumulating(self):
        return self._appendEventData in self._source.eventWorker.eventCallbacks

    def acquire(self):
        """Return a StreamContext that manages this object's accumulation lifetime."""
        return StreamContext(self)

    def __enter__(self):
        """Start accumulation when used as a ``with`` statement."""
        token = object()
        self.__dict__.setdefault("_with_tokens", []).append(token)
        self.accumulate(True, owner=token)
        return self

    def __exit__(self, *_):
        """Stop accumulation when the ``with`` block exits (unless someone
        else, e.g. a plot, still uses this Stream)."""
        self.accumulate(False, owner=self._with_tokens.pop())
        return False

    def to_frame(self):
        """Return accumulated data as a :class:`pandas.DataFrame`.

        The returned DataFrame has columns ``event`` (integer, 0-based within each
        step), ``scan_step`` (0-based step index), ``scan_value`` (the parameter
        value for that step, or NaN when no scan is defined), and a column named
        after the stream holding the measured value.

        Requires ``pandas``.
        """
        import pandas as pd

        rows = []
        if self.scan._parameters is None:
            for ev_idx, v in enumerate(self.data[0]):
                rows.append({"event": ev_idx, "scan_step": 0, "scan_value": float("nan"), self.name: v})
        else:
            for step_idx, step_data in enumerate(self.data):
                try:
                    step_val = float(self.scan[step_idx][0]) if len(self.scan[step_idx]) else float("nan")
                except Exception:
                    step_val = float("nan")
                for ev_idx, v in enumerate(step_data):
                    rows.append({"event": ev_idx, "scan_step": step_idx, "scan_value": step_val, self.name: v})
        return pd.DataFrame(rows)

    def to_array(self, index="pulse_id", name=None, unit=None, parameter=None, grid_specs=None):
        """Snapshot this Stream's currently accumulated data as a static ``escape.Array``.

        A one-shot conversion of whatever has been accumulated *so far* --
        not a live link back to this Stream -- bridging into the
        escape.storage ecosystem (index-aligned arithmetic, HDF5/zarr
        persistence, ``DataSet``, ...). Uses the same per-step "step/hist"
        data access ``HistPlot``/``ValueHistPlot``/:meth:`to_frame` already
        go through (``self.data``, ``self.lens()``, ``self.eventIds``) --
        including their caveat: a step beyond ``maxlen`` samples only has its
        *retained* (not full historical) samples included, same as
        :meth:`lens`.

        Parameters
        ----------
        index : "pulse_id" or array-like
            Per-event index for the resulting Array. ``"pulse_id"``
            (default) uses this Stream's own already-recorded event IDs
            (``self.eventIds``) -- ``DataManager.append()`` stores the event
            ID (bsread's pulse ID; see ``Event_SFEL.getEventId()``)
            alongside every sample already, for *every* accumulating
            Stream. There is no separate ``pulse_id`` Stream to build or
            accumulate for this, and nothing gets freshly (re-)subscribed
            from the dispatcher to produce it -- it's already there,
            unconditionally, the moment this Stream accumulates anything.
            Pass an explicit array only to override it (length must match
            this Stream's total accumulated sample count).
        name, unit : str, optional
            Default to this Stream's own ``.name``/``.unit``.
        parameter : dict, optional
            Override for the resulting Array's ``parameter`` (same
            ``{param_name: {"values": [...]}}`` shape, one value per step,
            as the default computed from this Stream's own ``scan``) --
            for a caller whose bins carry a physically meaningful scan
            parameter that this Stream's own ``.scan`` doesn't know about
            (e.g. ``eco.detector.bs_counter.BsStreamCounter``, whose
            internal ``Scan`` is keyed on a synthetic step index rather
            than the real scanned adjustable's values). Must have one
            value per step (``len(self.lens())``) per parameter, same as
            the default.
        grid_specs : dict, optional
            Forwarded to ``Array(grid_specs=...)`` so the result's
            ``.grid`` works for a grid/mesh-scanned Stream -- this Stream's
            own ``scan``/:meth:`to_frame` have no grid concept, so this is
            never filled in automatically, only from an explicit override.

        Returns
        -------
        escape.Array
            With ``step_lengths``/``parameter`` set from this Stream's scan
            structure if it has one (mirroring ``escape.storage.Scan``'s
            ``{param_name: {"values": [...]}}`` shape) -- a single implicit
            step otherwise -- or from the ``parameter``/``grid_specs``
            overrides above, if given.
        """
        from escape import Array

        # One snapshot for both: to_frame indexes values by event id, so the
        # two must not be an append apart (and iterating the live deques
        # races the EventWorker outright -- see DataManager.flat).
        flat_data, flat_ids = self.flat(with_ids=True)
        data = np.asarray(flat_data)
        if isinstance(index, str) and index == "pulse_id":
            idx = np.asarray(flat_ids)
        else:
            idx = np.asarray(index)
            if len(idx) != len(data):
                raise ValueError(
                    f"to_array: explicit index has {len(idx)} entries, but "
                    f"{len(data)} samples are currently accumulated."
                )

        name = name or self.name
        unit = unit or self.unit
        if parameter is None and self.scan._parameters is None:
            return Array(data=data, index=idx, name=name, unit=unit, grid_specs=grid_specs)

        step_lengths = self.lens()
        if parameter is None:
            parameter = {p: {"values": list(self.scan[p])} for p in self.scan.keys()}
        return Array(
            data=data, index=idx, step_lengths=step_lengths, parameter=parameter,
            name=name, unit=unit, grid_specs=grid_specs,
        )

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    # All per-step stats below return one value per scan step (one entry for
    # a Stream without a scan), reducing over that step's retained samples
    # (at most `maxlen`). An empty step gives nan.

    def _step_stat(self, func, *args, empty=np.nan):
        return [
            func(np.asarray(td), *args, axis=0) if len(td) else empty
            for td in self._dataManager.snapshot()
        ]

    def mean(self):
        return self._step_stat(np.mean)

    def std(self):
        return self._step_stat(np.std)

    def median(self):
        return self._step_stat(np.median)

    def sum(self):
        return self._step_stat(np.sum)

    def min(self):
        return self._step_stat(np.min)

    def max(self):
        return self._step_stat(np.max)

    def nanmean(self):
        return self._step_stat(np.nanmean)

    def nanstd(self):
        return self._step_stat(np.nanstd)

    def nanmedian(self):
        return self._step_stat(np.nanmedian)

    def nansum(self):
        return self._step_stat(np.nansum)

    def nanmin(self):
        return self._step_stat(np.nanmin)

    def nanmax(self):
        return self._step_stat(np.nanmax)

    def count(self):
        """True, uncapped per-step event count -- see DataManager.counts()."""
        return self._dataManager.counts()

    def centerPerc(self, perc=68.3):
        pervals = [50 - perc / 2.0, 50 + perc / 2.0]
        # np.percentile raises IndexError on an empty step (unlike mean/median/std,
        # which just emit a RuntimeWarning and return nan) -- match their behavior
        # so one still-empty scan step doesn't blow up a whole-array caller such as
        # Plot._getplotData().
        return self._step_stat(np.percentile, pervals, empty=np.full(2, np.nan))

    def nancenterPerc(self, perc=68.3):
        pervals = [50 - perc / 2.0, 50 + perc / 2.0]
        return self._step_stat(np.nanpercentile, pervals, empty=np.full(2, np.nan))

    # ------------------------------------------------------------------
    # Live running statistics
    # ------------------------------------------------------------------

    def _running_stat(self, stat, N_acc, weights, skipnan):
        engine = _RunningStat(stat, skipnan=skipnan)
        label = ("nan" if skipnan else "") + stat
        args = [self] if weights is None else [self, weights]
        name = f"{self.name}_running_{label}"
        if weights is not None:
            name += f"_weighted_by_{weights.name}"
        p = ProcObj(
            engine,
            args=args,
            returns_is_esc=[True],
            returns_names=[name],
            returns_units=[self.unit],
            # A running stat spans the whole accumulation window, not a scan
            # step -- like wrapFunc_singleOutput(), it deliberately does not
            # inherit self.scan.
            scan=Scan(),
            hold_last=True,
        )
        result = p.createChildren()[0]
        result.N_acc = N_acc  # plain, freely reassignable attribute -- see _RunningStat
        engine.owner = result
        return result

    def running_mean(self, N_acc=100, weights=None):
        """Live windowed mean, recomputed every event over the last ``N_acc`` samples.

        Returns a new Stream whose data is the current running mean -- one
        value per pulse, not a one-off snapshot. The window size is read from
        the *returned* Stream's ``.N_acc`` attribute on every event, so it can
        be changed at any time, mid-run, without recreating anything::

            rm = i0.running_mean(N_acc=200)
            rm.accumulate(True)
            ...
            rm.N_acc = 50   # takes effect from the next event onward

        Parameters
        ----------
        N_acc : int
            Window size: number of most recent samples averaged over.
        weights : Stream, optional
            Per-event weight stream (same window). If given, computes a
            weighted mean ``sum(w*x)/sum(w)`` over the window instead of a
            plain mean. Accumulating the result auto-subscribes both this
            Stream's and *weights*' real channel(s) (see :meth:`accumulate`).

        See Also
        --------
        running_nanmean, running_std, running_median, running_mad
        """
        return self._running_stat("mean", N_acc, weights, skipnan=False)

    def running_nanmean(self, N_acc=100, weights=None):
        """Like :meth:`running_mean`, but ignores nan-valued samples in the window."""
        return self._running_stat("mean", N_acc, weights, skipnan=True)

    def running_std(self, N_acc=100, weights=None):
        """Live windowed standard deviation (population, ddof=0), analogous to :meth:`running_mean`."""
        return self._running_stat("std", N_acc, weights, skipnan=False)

    def running_nanstd(self, N_acc=100, weights=None):
        """Like :meth:`running_std`, but ignores nan-valued samples in the window."""
        return self._running_stat("std", N_acc, weights, skipnan=True)

    def running_median(self, N_acc=100, weights=None):
        """Live windowed median, analogous to :meth:`running_mean`.

        With *weights*, uses a cumulative-weight-crossing weighted median
        (see the module-level ``_weighted_median`` helper) rather than the
        plain unweighted ``numpy.median``.
        """
        return self._running_stat("median", N_acc, weights, skipnan=False)

    def running_nanmedian(self, N_acc=100, weights=None):
        """Like :meth:`running_median`, but ignores nan-valued samples in the window."""
        return self._running_stat("median", N_acc, weights, skipnan=True)

    def running_mad(self, N_acc=100, weights=None):
        """Live windowed median absolute deviation, analogous to :meth:`running_mean`.

        ``median(abs(x - median(x)))`` over the window (unscaled -- multiply
        by ~1.4826 for a normal-consistent std estimate). With *weights*,
        both medians involved are weighted.
        """
        return self._running_stat("mad", N_acc, weights, skipnan=False)

    def running_nanmad(self, N_acc=100, weights=None):
        """Like :meth:`running_mad`, but ignores nan-valued samples in the window."""
        return self._running_stat("mad", N_acc, weights, skipnan=True)

    # ------------------------------------------------------------------
    # Array-mirroring API: filtering and categorisation
    # ------------------------------------------------------------------

    def filter(self, mask_or_lo, hi=None, *, on_change=None):
        """Return a new Stream that only accumulates events that pass a filter.

        ``filter(mask_stream)``
            Keep events where *mask_stream* is truthy (mirrors ``escape.Array``
            boolean indexing; ``i[pump]`` is shorthand). For live bsread streams
            the mask is evaluated per-event from the current message without
            requiring the mask stream to be separately accumulating. Use
            ``~pump`` for logical NOT.

        ``filter(lo, hi)``
            Keep events where ``lo <= self <= hi`` (mirrors ``Array.filter``).
            Plain numbers become labeled :class:`~escape.storage.lineage.Param`
            objects (``"<name> min"``/``"<name> max"``) that are read **per
            event**: change one (``p.value = ...``, an input field of
            ``escape.live.panel``, or the span of :meth:`filter_interactive`)
            and it applies from the next pulse on. Events already accumulated
            stay as they are. Pass your own Params to share them.

        Parameters
        ----------
        mask_or_lo : Stream or float or Param
        hi : float or Param, optional
            Required with a numeric *mask_or_lo*.
        on_change : {None, "reset"}
            ``"reset"``: when one of the limits changes, discard what the
            returned Stream has accumulated so far (see :meth:`reset_on_change`).

        Returns
        -------
        Stream

        Note
        ----
        Calling ``.accumulate(True)`` on the *returned* filtered Stream (or on
        anything built from it) automatically subscribes both the mask's and the
        filtered channel's real underlying channels -- there's no need to
        separately call ``mask_stream.accumulate(True)``.

        Filtering by the same mask Stream again returns the same Stream (with
        whatever it has accumulated so far), not a new one.

        See Also
        --------
        Stream.__getitem__ : ``i[pump]`` is shorthand for ``i.filter(pump)``.
        Stream.filter_interactive : pick the limits on a live histogram.
        """
        if isinstance(mask_or_lo, Stream):
            if hi is not None:
                raise TypeError("filter(mask_stream) takes no second argument")
            mask = mask_or_lo
        else:
            if hi is None:
                raise TypeError("filter(lo, hi) needs both limits (use -inf/inf for an open side)")
            p_lo = mask_or_lo if isinstance(mask_or_lo, Param) else Param(mask_or_lo, f"{self.name} min")
            p_hi = hi if isinstance(hi, Param) else Param(hi, f"{self.name} max")
            mask = (self >= p_lo) & (self <= p_hi)
        if on_change is None and mask is mask_or_lo:
            # stream[mask] twice gives the same live Stream (and its data).
            return self._cached_derived(
                ("filter", id(mask)),
                lambda: Stream(source=FilteredEventSource(self._source, mask, inner_stream=self)),
                mask,
            )
        filtered_src = FilteredEventSource(self._source, mask, inner_stream=self)
        filtered = Stream(source=filtered_src)
        if on_change == "reset":
            filtered.reset_on_change()
        elif on_change is not None:
            raise ValueError(f"on_change must be None or 'reset', got {on_change!r}")
        return filtered

    def filter_interactive(self, lo=None, hi=None, n_bins=50, update=0.5, timeout=5, on_change=None, **kwargs):
        """Live histogram of this scalar Stream with a draggable span; returns
        the Stream filtered to ``[lo, hi]`` (mirrors ``Array.filter_interactive``).

        The histogram shows the Stream's rolling buffer (the retained recent
        events, like :meth:`plot_hist`) and refreshes every *update* seconds.
        Dragging the span (or typing min/max) sets the limits, which apply from
        the next pulse on; events accumulated before stay. The limits are
        :class:`~escape.storage.lineage.Param`\\ s, so ``escape.live.panel`` shows
        them as input fields too. Accumulation of this Stream is switched on
        (needed for the histogram) and left on when the window closes. The
        selector is the returned Stream's ``.tool``. Needs an interactive
        matplotlib backend.

        Parameters
        ----------
        lo, hi : float or Param, optional
            Initial limits; default: the range of the data seen at call time.
        n_bins : int
            Histogram bins.
        update : float
            Histogram refresh interval in seconds.
        timeout : float
            How long to wait for the first events.
        on_change : {None, "reset"}
            As in :meth:`filter`.
        **kwargs
            Passed to :class:`~escape.hist_select.HistogramFilter`.
        """
        from escape.hist_select import HistogramFilter

        with _held(self):  # until the tool (its owner from then on) exists
            self._wait_for_samples(timeout)
            if np.prod(self._peek_shape(), dtype=int) > 1:
                raise NotImplementedError("filter_interactive needs a scalar-valued Stream.")
            tool = HistogramFilter(self, bins=n_bins, values=self._rolling_values(), label=f"{self.name} ({self.unit})", **kwargs)
            self._own_by_tool(tool)
        lo = tool.range[0] if lo is None else lo
        hi = tool.range[1] if hi is None else hi
        p_lo = lo if isinstance(lo, Param) else Param(lo, f"{self.name} min")
        p_hi = hi if isinstance(hi, Param) else Param(hi, f"{self.name} max")
        tool.link(p_lo, p_hi)

        def tick():
            try:
                tool.refresh_values(self._rolling_values())
            except Exception as exc:  # keep the timer alive across a bad tick
                print(f"filter_interactive refresh error: {exc}")

        if update:
            timer = tool.fig.canvas.new_timer(interval=int(update * 1000))
            timer.add_callback(tick)
            timer.start()
            tool._timer = timer
            tool.fig.canvas.mpl_connect("close_event", lambda _e: timer.stop())
        filtered = self.filter(p_lo, p_hi, on_change=on_change)
        filtered.tool = tool
        return filtered

    def _own_by_tool(self, tool):
        """Keep accumulating (for the tool's histogram) until its figure closes."""
        self.accumulate(True, owner=tool)
        tool.fig.canvas.mpl_connect("close_event", lambda _e: self.accumulate(False, owner=tool))

    def snapshot(self, with_ids=False):
        """This Stream's retained samples, copied under the append lock.

        See :meth:`DataManager.snapshot`. ``.data``/``.eventIds`` are the
        live deques and must not be iterated while the EventWorker runs.
        """
        return self._dataManager.snapshot(with_ids=with_ids)

    def flat(self, with_ids=False):
        """:meth:`snapshot`, flattened across steps, oldest first."""
        return self._dataManager.flat(with_ids=with_ids)

    def _rolling_values(self):
        """The retained (rolling-buffer) samples of this Stream, flat."""
        return np.asarray(self.flat(), dtype=float)

    # -- tunable parameters -------------------------------------------------

    def _upstream_params(self):
        """Every :class:`~escape.storage.lineage.Param` this Stream depends
        on, walking its (live) derivation graph. Also what
        ``escape.live.upstream_params``/``panel`` use for Streams."""
        out, seen = [], set()

        def visit(x):
            if isinstance(x, Stream):
                walk(x)
            elif isinstance(x, Param) and x not in out:
                out.append(x)

        def walk(stream):
            if id(stream) in seen:
                return
            seen.add(id(stream))
            parent = getattr(stream, "_graph_parent", None)
            if parent is not None:
                for dep in parent[1].values():
                    visit(dep)
                return
            src = stream._source
            if isinstance(src, FilteredEventSource):
                visit(src._inner_stream)
                visit(src._mask)
            elif isinstance(src, ProcSource):
                for a in src.procObj.args:
                    visit(a)
                for v in src.procObj.kwargs.values():
                    visit(v)

        walk(self)
        return out

    @property
    def params(self):
        """Every :class:`~escape.storage.lineage.Param` this Stream depends on."""
        return self._upstream_params()

    def clear(self):
        """Discard everything this Stream has accumulated so far (accumulation
        itself carries on)."""
        self._dataManager.clear()

    def reset_on_change(self, flag=True):
        """With ``flag=True``, :meth:`clear` this Stream whenever one of the
        Params it depends on changes -- so its statistics only ever contain
        events taken with the current settings. ``False`` switches it off.
        (Default behaviour without this: a change applies to new events only
        and the accumulated ones stay.)"""
        for remove in getattr(self, "_reset_removers", []):
            remove()
        self._reset_removers = [p.observe(self.clear) for p in self.params] if flag else []
        return self

    def _show_params(self, params):
        """Display input fields for this Stream's Params (notebook), see
        ``escape.live.panel``. Used by the ``params=`` option of the plots."""
        from escape.live import panel

        box = panel(self, params=params)
        try:
            from IPython import get_ipython
            from IPython.display import display

            if get_ipython() is not None:
                display(box)
        except ImportError:  # pragma: no cover
            pass
        return box

    def element(self, index):
        """Select a single element from this Stream's per-event array value.

        For an array-valued channel (e.g. a boolean event-code set such as
        ``SAR-CVME-TIFALL5:EvtSet``), returns a new scalar-valued Stream whose
        data is ``raw_value[index]`` for each event -- live, not a one-off
        snapshot. The result is a normal Stream, so it can itself be used as
        a filter mask on another Stream: ``other[evtset.element(25)]`` (or
        the ``evtset[25]`` shorthand via :meth:`__getitem__`) accumulates
        *other*'s events only where bit 25 of the event set is set.

        Calling ``.accumulate(True)`` on the result (or on anything built from
        it, e.g. ``other[evtset[25]]``) automatically subscribes the real
        underlying channel (``evtset``'s) -- there's no need to separately
        call ``evtset.accumulate(True)``.

        Asking for the same element again returns the same Stream (with
        whatever it has accumulated so far), not a new one.

        Parameters
        ----------
        index : int
            Index into the per-event array. Ordinary numpy indexing rules
            apply (negative indices count from the end).

        Returns
        -------
        Stream
        """
        # `index` is passed as an explicit (non-esc) ProcObj arg rather than
        # closed over in the lambda, so it shows up as a real constant node
        # to anything walking the ProcObj graph (see escape.stream.graph) --
        # a value baked into a closure is otherwise invisible to that walk.
        index_func = lambda arr, idx: arr[idx]
        # Opt into escape.stream.pipeline_codegen: given the already-computed
        # source expressions for [arr, idx], return the equivalent Python
        # expression for this op.
        index_func._graph_codegen = lambda arg_exprs: f"{arg_exprs[0]}[{arg_exprs[1]}]"

        def build():
            p = ProcObj(
                index_func,
                args=[self, index],
                returns_is_esc=[True],
                returns_names=[f"{self.name}[{index}]"],
                returns_units=[self.unit],
                scan=self.scan,
            )
            return p.createChildren()[0]

        if isinstance(index, (int, np.integer)):
            # stream[i] twice gives the same live Stream (and its data).
            return self._cached_derived(("element", int(index)), build)
        return build()

    def _cached_derived(self, key, build, *anchors):
        """Return the Stream built earlier for *key* if it still exists (and
        every *anchor*, e.g. the mask Stream, is still the same object --
        ``id()`` values can be reused), else ``build()`` and remember it.
        Weak references only: the cache never keeps a Stream alive (an
        accumulating one is kept alive by the EventWorker's callbacks)."""
        hit = self._derived_cache.get(key)
        if hit is not None:
            ref, anchor_refs = hit
            obj = ref()
            if obj is not None and all(r() is a for r, a in zip(anchor_refs, anchors)):
                return obj
        obj = build()
        self._derived_cache[key] = (weakref.ref(obj), [weakref.ref(a) for a in anchors])
        return obj

    def __getitem__(self, key):
        """Index a Stream.

        Parameters
        ----------
        key : Stream
            Boolean mask — returns ``self.filter(key)``.  Use ``~mask`` for
            logical NOT.
        key : slice
            Returns accumulated data as a numpy array.  ``s[:100]`` gives the
            first 100, ``s[-200:]`` the last 200, across all scan steps.
        key : int
            Returns ``self.element(key)`` -- a new live Stream of that single
            element from this Stream's per-event array value. Only meaningful
            when this Stream's raw value is itself an array (e.g. an
            event-code-set channel); the slice form above is for accumulated
            *sample* access on any Stream and is a different operation.
        """
        if isinstance(key, Stream):
            return self.filter(key)
        if isinstance(key, slice):
            return np.array(self.flat()[key])
        if isinstance(key, (int, np.integer)):
            return self.element(key)
        raise TypeError(
            f"Stream index must be a Stream (for filtering), a slice (for "
            f"data access), or an int (to select one element of a per-event "
            f"array value), not {type(key).__name__}"
        )

    def digitize(self, bins=None, **kwargs):
        """Create a binning template for this channel's values.

        Mirrors ``escape.Array.digitize()``.  Returns a :class:`StreamBinning`
        whose ``.categorize(other)`` produces a new Stream binned by *self*'s
        values.

        The bin edges are kept as a labeled
        :class:`~escape.storage.lineage.Param` (``"<name> bins"``, also
        ``binning.bins_param``): set a new value and the binning changes from
        the next pulse on. Because the bins define the scan steps, that
        **discards everything accumulated under the old bins** in the
        categorized Streams (and Streams derived from them).

        Without *bins* (``stream.digitize()``) this is :meth:`digitize_interactive`.

        Parameters
        ----------
        bins : array-like of float or Param, optional
            Monotonically increasing bin edges.

        Returns
        -------
        StreamBinning

        Example
        -------
        ratio_vs_t = t.digitize(np.linspace(-2, 2, 41)).categorize(i / i0)
        """
        if bins is None:
            return self.digitize_interactive(**kwargs)
        if kwargs:
            raise TypeError(f"digitize() got unexpected keyword arguments {sorted(kwargs)}")
        return StreamBinning(self, bins)

    def digitize_interactive(self, n_bins=10, update=0.5, timeout=5, **kwargs):
        """Live histogram of this scalar Stream with a draggable span for the
        region to bin and controls for the bins (rounded size / size / number
        of bins -- see :class:`~escape.hist_select.HistogramDigitizer`).
        Returns the :class:`StreamBinning`, ready for ``.categorize(...)``
        (mirrors ``Array.digitize_interactive``); the selector is its ``.tool``.

        The histogram shows the Stream's rolling buffer (like :meth:`plot_hist`)
        and refreshes every *update* seconds. Changing the span or the bin
        specification re-bins from the next pulse on and **discards what was
        accumulated under the old bins** (see :meth:`digitize`). Accumulation
        of this Stream is switched on and left on when the window closes.
        Needs an interactive matplotlib backend.

        Parameters
        ----------
        n_bins : int
            Roughly how many bins the initial bin size should give.
        update : float
            Histogram refresh interval in seconds.
        timeout : float
            How long to wait for the first events.
        **kwargs
            Passed to :class:`~escape.hist_select.HistogramDigitizer`
            (``mode``, ``align``, ``bins`` = histogram bins rule, ...).
        """
        from escape.hist_select import HistogramDigitizer

        with _held(self):  # until the tool (its owner from then on) exists
            self._wait_for_samples(timeout)
            if np.prod(self._peek_shape(), dtype=int) > 1:
                raise NotImplementedError("digitize_interactive needs a scalar-valued Stream.")
            tool = HistogramDigitizer(
                self, n_bins=n_bins, values=self._rolling_values(), label=f"{self.name} ({self.unit})", **kwargs
            )
            self._own_by_tool(tool)
        bins = Param(tool.bins.copy(), f"{self.name} bins")
        tool.link(bins)

        def tick():
            try:
                tool.refresh_values(self._rolling_values())
            except Exception as exc:  # keep the timer alive across a bad tick
                print(f"digitize_interactive refresh error: {exc}")

        if update:
            timer = tool.fig.canvas.new_timer(interval=int(update * 1000))
            timer.add_callback(tick)
            timer.start()
            tool._timer = timer
            tool.fig.canvas.mpl_connect("close_event", lambda _e: timer.stop())
        binning = StreamBinning(self, bins)
        binning.tool = tool
        return binning

    def categorize(self, other_stream):
        """Apply this Stream's scan structure to *other_stream*.

        Mirrors ``escape.Array.categorize()``.  Returns a new Stream that
        accumulates *other_stream*'s data using *self*'s scan step assignments.

        Multiple Streams may share the same ``Scan`` this way — including one
        built against a hand-written, non-bsread parameter source for
        externally driven categorization (see the :class:`Scan` docstring) —
        each safely keeps its own accumulated data in step with the others.

        Parameters
        ----------
        other_stream : Stream

        Returns
        -------
        Stream
        """
        result = Stream(source=other_stream._source, scan=self.scan)
        # See the identical note in StreamBinning.categorize() -- `_source` is
        # shared with other_stream, so `_graph_parent` is what actually
        # records the "regrouped by self's scan" relationship for graph.py.
        result._graph_parent = (
            "categorize_scan",
            {"data": other_stream, "scan_from": self},
        )
        return result

    def categorizeBy(self, key_stream, binning_def, side="left"):
        """Bin *self* by the value of *key_stream* (legacy method).

        Prefer ``key_stream.digitize(bins).categorize(self)`` for new code.
        """
        if isinstance(binning_def, float):
            s = Scan(
                parameters=[key_stream],
                precision={key_stream.name: binning_def},
            )
        elif np.iterable(binning_def):
            s = digitizeScan(key_stream, binning_def)
        else:
            raise ValueError("binning_def must be a float or an iterable of edges")
        result = Stream(source=self._source, scan=s)
        # See the identical note in StreamBinning.categorize().
        result._graph_parent = (
            "categorizeBy",
            {"data": self, "key": key_stream, "binning": binning_def},
        )
        return result

    # ------------------------------------------------------------------
    # Pipeline offload
    # ------------------------------------------------------------------

    def to_pipeline_server(
        self, name, pipeline_client=None, output_name=None,
        additional_config=None, redeploy=True,
    ):
        """Run this Stream's computation on the PSI pipeline server (``cam_server``)
        instead of in this client, and publish the result as a new bsread stream.

        Walks this Stream's computation graph (:func:`escape.stream.graph.build_graph`),
        auto-generates the equivalent ``process(data, pulse_id, timestamp,
        parameters)`` script
        (:func:`escape.stream.pipeline_codegen.generate_process_script`), and
        deploys it as a ``pipeline_type: "stream"`` instance on cam_server,
        subscribed to exactly the real channels this Stream depends on. This
        is the automated version of the manual workflow demonstrated in
        ``example_pipeline_offload.ipynb`` -- validated against the real
        Bernina cam_server; read that notebook first if any of this is
        surprising.

        Requires the optional ``cam_server`` package (``pip install
        cam_server``) and ``networkx`` (see :mod:`escape.stream.graph`) --
        both imported lazily, so merely importing ``escape.stream`` needs
        neither.

        Parameters
        ----------
        name : str
            The pipeline instance id *and* (unless *output_name* is given)
            the key under which the result is published in the output
            stream. Keep this short and unambiguous -- e.g. prefixed
            ``test_<you>_...`` for anything experimental -- since it is a
            real, visible name on a server shared with other beamline work.
        pipeline_client : cam_server.PipelineClient, optional
            An existing client to reuse (e.g. already pointed at a
            non-default server address). Defaults to a fresh
            ``PipelineClient()`` (``http://sf-daqsync-01:8889/`` unless
            overridden).
        output_name : str, optional
            Output field name, if different from *name*.
        additional_config : dict, optional
            Extra keys merged into the instance config (e.g.
            ``dispatcher_url``) -- see ``cam_server/pipeline/utils.py``'s
            ``connect_to_stream()`` for what a ``"stream"``-type instance
            understands.
        redeploy : bool
            If an instance named *name* is already running, stop it first
            and create a fresh one (default). This is the only redeploy
            strategy implemented right now -- cam_server also supports a
            cheaper in-place hot-reload (``set_function_script`` /
            ``reload=True``) when only the script body changed and the
            channel wiring didn't, but that path isn't wired up here yet.

        Returns
        -------
        (instance_id, stream_address)
            *stream_address* is a raw ``tcp://host:port`` bsread address --
            **not** a dispatcher-registered channel name. Read it directly:
            ``bsread.Source(host=..., port=...)`` (see
            ``cam_server_client.utils.get_host_port_from_stream_address`` to
            parse it, and Part 4 of the example notebook to read it). There
            is currently no automatic way to wrap that address back into a
            client-side ``Stream`` (the existing ``EventSource`` only knows
            how to subscribe to dispatcher channel *names*, not raw
            addresses) -- a natural next piece, not yet built.

        What can and can't be translated
        ---------------------------------
        Covers exactly what was validated live: real channels, constants,
        arithmetic operators, ``element()``/indexing, opposite-mask
        ``filter()``/``[mask]`` pairs (all stateless, recomputed fresh every
        event), and the plain (unweighted, non-nan-skipping)
        ``running_mean``/``running_std``/``running_median``/``running_mad``
        family (the one *stateful* op, translated to an explicit
        module-level ``deque`` since cam_server's ``"stream"`` pipeline type
        gives ``process()`` no ``init``/state argument of its own -- unlike
        its ``"custom"`` type, see the mapping table in the example
        notebook). Anything else -- ``categorize()``/``digitize()`` (a
        scan-step concept with no meaning in a stateless per-event server
        script), weighted or nan-skipping running stats, or a function this
        module doesn't recognize -- raises ``NotImplementedError`` naming
        exactly what's missing, rather than silently deploying code that
        doesn't match what this Stream actually computes.

        Making a custom function pipeline-compatible
        ----------------------------------------------
        If you write your own derived-Stream constructor (like ``element()``)
        and want ``to_pipeline_server()`` to handle it, give the function you
        pass to ``ProcObj`` a ``_graph_codegen`` attribute -- a callable that
        takes the already-generated source expression for each *positional*
        ``ProcObj`` arg (in order, constants included, rendered as their
        ``repr()``) and returns the Python expression computing this node's
        value from them, as plain text. This only works for **stateless**
        ops -- computed fresh every event from this event's own inputs, nothing
        remembered across calls. ``element()``'s own implementation is the
        template::

            index_func = lambda arr, idx: arr[idx]
            index_func._graph_codegen = lambda arg_exprs: f"{arg_exprs[0]}[{arg_exprs[1]}]"
            p = ProcObj(index_func, args=[self, index], ...)

        ``generate_process_script`` wraps the returned expression in a
        ``None``-propagation guard automatically (if any *Stream-valued* arg
        is ``None`` this event, the whole node is ``None`` too) -- your
        ``_graph_codegen`` callable only needs to return the "happy path"
        expression, not handle ``None`` itself.

        If your op needs to remember something **across** events (a window,
        a counter, an EMA, ...) that's a fundamentally different, harder
        case -- ``_graph_codegen`` alone can't express it, since it only
        emits one expression, not a persistent module-level variable plus an
        update rule. There's no generic protocol for that yet; the only
        stateful op supported today (``_RunningStat``, behind
        ``running_mean``/etc.) is special-cased directly in
        ``pipeline_codegen._emit_running_stat`` rather than going through a
        generic hook -- follow that function as the template if you need a
        second stateful op, or write the ``process()`` script for that
        Stream by hand instead of calling ``to_pipeline_server()`` on it.

        Examples
        --------
        ::

            isref = evtset.element(5)
            ratio = i[~isref] / i[isref].running_mean(N_acc=5)
            instance_id, stream_address = ratio.to_pipeline_server("test_htlemke_ratio")
            ...
            pipeline_client.stop_instance(instance_id)   # always clean up
        """
        from .pipeline_codegen import generate_process_script

        if pipeline_client is None:
            from cam_server import PipelineClient
            pipeline_client = PipelineClient()

        script = generate_process_script(self, output_name=output_name or name)
        channels = _collect_source_channels(self._source)

        config = {
            "pipeline_type": "stream",
            "function": f"{name}.py",
            "bsread_channels": channels,
        }
        if additional_config:
            config.update(additional_config)

        if redeploy and pipeline_client.is_instance_running(name):
            pipeline_client.stop_instance(name)

        pipeline_client.set_user_script(config["function"], script)
        return pipeline_client.create_instance_from_config(config, instance_id=name)

    # ------------------------------------------------------------------
    # Live plots
    # ------------------------------------------------------------------

    def _wait_for_data(self, timeout=5):
        ew = self._source.eventWorker
        # A channel change reconnects the stream; don't spend the timeout on it.
        if ew is not None:
            ew.wait_for_restart()
        channels = self._channels()
        handler = getattr(ew, "_eventHandler", None)
        awaiting = getattr(handler, "awaiting_data", None)
        version = object()  # forces the first (re)computation below
        while len(self) < 2:
            # Data of a late channel (own dispatcher connection) arrives that
            # much later. A split found during the wait (a fresh session does
            # not know yet that a Jungfrau ROI is 12 s late) restarts the
            # clock with the new delay: the late connection's first pulses
            # are older than anything the prompt one has kept for them.
            if getattr(handler, "group_version", None) != version:
                version = getattr(handler, "group_version", None)
                delay = handler.expected_delay(channels) if hasattr(handler, "expected_delay") else 0.0
                deadline = time.time() + timeout + delay
            if time.time() > deadline and not (awaiting and awaiting(channels)):
                msg = f"no data for {self.name!r} (channels: {', '.join(channels) or '-'}) after {timeout + delay:.0f} s."
                if self._stopped_by_error:
                    msg += f"\n  stopped after repeated errors in its computation: {self._stopped_by_error}"
                if ew is not None:
                    msg += "\n" + ew.diagnose(channels)
                raise TimeoutError(msg)
            time.sleep(0.05)

    def _wait_for_samples(self, timeout=5, n_samples=100, extra=2.0):
        """Wait (up to *timeout*, raising if not even 2 samples arrive) for the
        first events, then up to *extra* more seconds for ``n_samples`` --
        so an interactive tool starts from a histogram of more than a
        handful of events."""
        self._wait_for_data(timeout)
        deadline = time.time() + extra
        while len(self) < n_samples and time.time() < deadline:
            time.sleep(0.05)

    def _peek_shape(self):
        """Shape of the most recently accumulated raw sample, () if scalar
        or if no data has arrived yet."""
        for step in self.data:
            if len(step):
                return np.shape(step[-1])
        return ()

    def plot_hist(self, update=0.5, axes=None, timeout=5, n_bins=50, N_acc=100, params=None):
        """Value-distribution or scan-count histogram with live updates.

        Routes to :class:`ValueHistPlot` (no scan) or :class:`HistPlot` (scan)
        for a scalar Stream. For an **array-valued** Stream (e.g. a per-event
        waveform or an event-code-set channel), routes instead to
        :class:`~escape.stream.plots.WaterfallPlot` -- a 2D live image, rows =
        the last *N_acc* events, columns = array index -- since neither a
        value histogram nor a scan-step-count histogram is meaningful
        per array element.
        """
        if axes is None:
            fig, axes = plt.subplots()
        else:
            fig = axes.figure
        with _held(self):  # until the plot (its owner from then on) exists
            self._wait_for_data(timeout)
            if np.prod(self._peek_shape(), dtype=int) > 1:
                fig.suptitle(f"{self.name}  (live, last {N_acc} events)")
                hp = plots.WaterfallPlot(self, N_acc=N_acc, axes=axes, update_interval=update or 0.5)
            else:
                has_scan = self.scan._parameters is not None
                fig.suptitle(f"{self.name}  histogram" if has_scan else f"{self.name}  value distribution")
                hp = plots.HistPlot(self, axes=axes) if has_scan else plots.ValueHistPlot(self, axes=axes, n_bins=n_bins)
        hp.plot()
        if update:
            hp.start(interval=update)
        self._histPlot = hp
        if params:
            self._show_params(params)
        return hp

    def plot_med(self, update=0.5, axes=None, timeout=5, peak_overlay=True, label=None, params=None):
        """Median + percentile bands with live updates.

        peak_overlay : bool
            Show a live peak-analysis overlay (center + FWHM, see
            ``escape.stream.plots.find_peak``) on top of the median line.
            Defaults to ``True``; pass ``False`` to opt out (e.g. for a
            channel that isn't peak-shaped).
        label : str, optional
            Title/y-axis label to use instead of ``self.name`` (the raw
            channel this Stream subscribes to) -- e.g. a counter wrapping
            this Stream passing its own, friendlier name. Defaults to
            ``self.name``.
        """
        title = label if label is not None else self.name
        if axes is None:
            fig, axes = plt.subplots()
            fig.suptitle(f"{title}  median")
        with _held(self):  # until the plot (its owner from then on) exists
            self._wait_for_data(timeout)
            mp = plots.Plot(self, axes=axes, peak_overlay=peak_overlay, label=label)
        mp.plot()
        if update:
            mp.start(interval=update)
        self._medPlot = mp
        if params:
            self._show_params(params)
        return mp

    def plot(self, rate_Hz=1.0, n_history=200, axes=None, timeout=5, params=None):
        """Live view of the current value, redrawn at *rate_Hz*.

        The generic fallback live plot: ignores scan structure entirely,
        always shows the most recently accumulated sample(s) -- exactly what
        you want for a derived, no-scan Stream such as a live-normalized
        detector trace (``(a[~mask] / a[mask].running_mean(N_acc=50)).plot()``).

        For an **array-valued** Stream shows the single latest snapshot as a
        line (x = array index). For a **scalar** Stream shows a rolling trend
        of the last *n_history* samples (x = recent event index). See
        :class:`~escape.stream.plots.TracePlot`.

        Parameters
        ----------
        rate_Hz : float
            Redraw rate in Hz (``rate_Hz=1`` -> once per second). ``0``/
            ``None`` draws once and does not start live updates.
        n_history : int
            Scalar Streams only: how many recent samples to show as a trend.
        """
        if axes is None:
            fig, axes = plt.subplots()
        interval = 1.0 / rate_Hz if rate_Hz else 1.0
        with _held(self):  # until the plot (its owner from then on) exists
            self._wait_for_data(timeout)
            tp = plots.TracePlot(self, axes=axes, n_history=n_history, update_interval=interval)
        tp.plot()
        if rate_Hz:
            tp.start(interval=interval)
        self._tracePlot = tp
        if params:
            self._show_params(params)
        return tp

    def plot_corr(self, xVar=None, Npoints=300, update=0.5, axes=None, timeout=5,
                  default_x="lab_time", N_acc=100):
        """Correlation / trend plot against *xVar*, live-updating.

        With no *xVar*, defaults to a live ``lab_time`` Stream (wall-clock
        seconds) bound to this Stream's own EventWorker -- i.e. a live "value
        vs time" trend plot with no arguments needed. Pass
        ``default_x='pulse_id'`` to default to pulse ID instead, or an
        explicit Stream for *xVar* to correlate against any other channel.

        The representation is chosen automatically once data is available:

        - scalar vs scalar -> the classic matched-by-pulse-ID scatter
          (:class:`~escape.stream.plots.PlotCorrelation`).
        - array vs scalar (either side) -> a 2D history image
          (:class:`~escape.stream.plots.WaterfallPlot`), rows ordered by the
          scalar Stream's live value (e.g. array-valued channel vs time).
        - array vs array, same shape -> every element of the last *Npoints*
          matched events, pooled into one dense scatter -- a true
          element-by-element correlation isn't otherwise representable as a
          single 2D plot.
        - array vs array, different shape -> raises ``ValueError``; not
          representable.
        """
        ew = self._source.eventWorker
        if xVar is None:
            if default_x not in ("pulse_id", "lab_time"):
                raise ValueError("default_x must be 'lab_time' or 'pulse_id'")
            # Its own Stream of the pseudo-channel, taking its values from the
            # same events as this one (a late channel's events come later).
            xVar = Stream(default_x, ew)
            xVar._group_follow = self

        if axes is None:
            fig, axes = plt.subplots()
        else:
            fig = axes.figure
        with _held(self, xVar):  # until the plot (their owner from then on) exists
            cp = self._make_corr_plot(xVar, fig, axes, timeout, Npoints, update, N_acc)
        cp.plot()
        if update:
            cp.start(interval=update)
        self._corrPlot = cp
        return cp

    def _make_corr_plot(self, xVar, fig, axes, timeout, Npoints, update, N_acc):
        self._wait_for_data(timeout)
        xVar._wait_for_data(timeout)
        # Pulses are matched by id: if one side arrives later (own dispatcher
        # connection), the other must keep that much more history.
        handler = getattr(self._source.eventWorker, "_eventHandler", None)
        if hasattr(handler, "expected_delay"):
            delay = handler.expected_delay(self._channels() + xVar._channels())
            if delay:
                plots._grow_buffers(Npoints + int(120 * delay), self, xVar)

        y_arr = np.prod(self._peek_shape(), dtype=int) > 1
        x_arr = np.prod(xVar._peek_shape(), dtype=int) > 1

        if y_arr and not x_arr:
            fig.suptitle(f"{self.name}  vs  {xVar.name}  (live)")
            cp = plots.WaterfallPlot(self, x_stream=xVar, N_acc=N_acc, axes=axes, update_interval=update or 0.5)
        elif x_arr and not y_arr:
            fig.suptitle(f"{xVar.name}  vs  {self.name}  (live)")
            cp = plots.WaterfallPlot(xVar, x_stream=self, N_acc=N_acc, axes=axes, update_interval=update or 0.5)
        elif y_arr and x_arr:
            y_shape, x_shape = self._peek_shape(), xVar._peek_shape()
            if y_shape != x_shape:
                raise ValueError(
                    f"plot_corr: {self.name!r} (shape {y_shape}) and {xVar.name!r} "
                    f"(shape {x_shape}) are both array-valued with different "
                    f"shapes -- element-by-element correlation isn't defined."
                )
            fig.suptitle(f"{self.name}  vs  {xVar.name}  (live, pooled elements)")
            cp = plots.PlotCorrelation(xVar, self, Nlast=Npoints, axes=axes, flatten_arrays=True)
        else:
            fig.suptitle(f"{self.name}  vs  {xVar.name}")
            cp = plots.PlotCorrelation(xVar, self, Nlast=Npoints, axes=axes)
        return cp

    def __repr__(self):
        n = len(self)
        steps = len(self.scan)
        scan_info = (
            f", {steps} scan step{'s' if steps != 1 else ''}"
            if self.scan._parameters
            else ""
        )
        return f"Stream({self.name!r}, unit={self.unit!r}, n={n}{scan_info})"


# ---------------------------------------------------------------------------
# Grid — live N-D reshaping/plotting of a Stream binned by 2+ parameters
# ---------------------------------------------------------------------------
#
# The live counterpart of escape.storage.Grid -- deliberately mirrors its
# shape, method names, and "plot=True for essentially every reduction
# method" pattern (see escape.storage.storage.Grid /
# _make_grid_scan_wrapper), but built on a live escape.stream.Stream
# (already binned by an N-parameter escape.stream.Scan -- see Scan's own
# docstring on multi-parameter binning) instead of a post-hoc
# escape.storage.Array/Scan. No new binning machinery needed: Scan already
# keys bins on the tuple of however many parameters it's given, so a
# 2-parameter Scan already produces exactly the per-(x_index, y_index) bins
# a grid needs -- Grid here is only the reshape-into-an-array-and-plot
# layer on top, same division of responsibility as the storage side
# (Scan partitions events into steps; Grid reshapes/plots those steps as
# an N-D array).
#
# NOTE distinct from escape.storage.Scan/Grid: this Scan/Stream/Grid live
# in escape.stream and share the *name* "Scan"/"Grid" with the
# escape.storage classes on purpose (escape.stream is meant to mirror the
# Array API -- see escape/stream/escape_stream.py's own module docstring),
# but are otherwise unrelated implementations. Worth being deliberate about
# which one you mean when both are in scope.

_GRID_REDUCE_METHODS = ["mean", "std", "median", "sum", "min", "max", "count"]


def _make_grid_stream_wrapper(method_name):
    def _wrapper(self, plot=False, **plot_kws):
        """Wraps Stream.{method}() with grid reshaping and optional live plotting.

        Parameters
        ----------
        plot : bool, optional
            If True, also (re)draw this stat as a live 2D heatmap -- see
            :meth:`Grid.plot`. Returns ``(grid_array, GridPlot)`` in that
            case instead of just ``grid_array``.
        **plot_kws
            Forwarded to :meth:`Grid.plot` when ``plot=True`` (ignored
            otherwise).
        """
        values = getattr(self.stream, method_name)()
        grid_data = self.to_grid(values)
        if plot:
            gp = self.plot(stat=method_name, **plot_kws)
            return grid_data, gp
        return grid_data

    _wrapper.__name__ = method_name
    _wrapper.__doc__ = (_wrapper.__doc__ or "").replace("{method}", method_name)
    return _wrapper


class Grid:
    """Live reshaping (and optional live plotting) of a Stream binned by
    2 or more parameters into a rectangular N-D array -- the live
    counterpart of :class:`escape.storage.storage.Grid`.

    Parameters
    ----------
    stream : Stream
        A Stream already bound to a multi-parameter ``Scan`` (i.e. built
        via ``Stream(source=..., scan=Scan(parameters=[p0, p1, ...]))``,
        directly or via arithmetic on such a Stream) -- see the module
        docstring above. Each of that Scan's parameters supplies one
        integer coordinate per event (e.g. a step/grid index along that
        axis), and ``stream.scan._values`` (one entry per discovered bin)
        is read directly as the grid coordinates -- rounded to the nearest
        integer, so a parameter is free to report its index as ``2`` or
        ``2.0`` interchangeably.
    shape : tuple of int
        Grid shape, e.g. ``(n_x, n_y)`` -- fastest-varying axis last, same
        convention as ``escape.storage.Grid``/numpy.
    positions : sequence of array-like, optional
        Real-world coordinate values for each axis (e.g. actual motor
        positions, not just indices 0..n-1), used for axis
        ticks/labels when plotting. One array per axis, same order as
        ``shape``.
    dimension_names : sequence of str, optional
        Axis labels for plotting, same order as ``shape``.

    Examples
    --------
    ::

        x_idx, y_idx = _StepIndexSource(), _StepIndexSource()  # or reuse a
                                                                # real StepScan's
                                                                # own indices
        grid_scan = Scan(parameters=[x_idx, y_idx])
        binned = Stream(source=some_detector_stream._source, scan=grid_scan)
        binned.accumulate(True)
        grid = Grid(binned, shape=(10, 8), positions=[xs, ys],
                    dimension_names=["x", "y"])
        grid.mean(plot=True)          # live-updating 2D heatmap of the mean
        grid.fill_count()             # (filled, total, percent)
    """

    def __init__(self, stream, shape, positions=None, dimension_names=None):
        self.stream = stream
        self.shape = tuple(int(s) for s in shape)
        self.positions = positions
        self.dimension_names = dimension_names
        self._live_plots = {}

    def get_grid_indices(self):
        """Integer grid coordinate (one tuple per discovered bin, same
        order as ``self.stream.data``) for every step this Grid's Stream
        has seen so far -- read directly off the underlying Scan's
        parameter values, rounded to the nearest integer."""
        return [
            tuple(int(round(v)) for v in step) for step in self.stream.scan._values
        ]

    def to_grid(self, values):
        """Reshape a list of per-step values (in ``self.stream.data``
        order -- exactly what ``self.stream.mean()``/``.std()``/etc.
        return) into an array of ``self.shape``, NaN-filled for any grid
        cell not discovered/visited yet.

        A per-step value may itself be an array (e.g. reducing an
        array-valued channel, such as a multi-ROI intensity channel, still
        gives one array per step) -- the returned array's shape is then
        ``self.shape + value_shape``, matching
        ``escape.storage.Grid.to_grid()``'s own handling of this case
        (confirmed directly: silently discarding non-scalar values here
        used to leave the whole grid NaN with no error, for exactly a real
        multi-ROI bs channel).
        """
        values = list(values)
        if not values:
            return np.full(self.shape, np.nan, dtype=float)
        value_shape = np.shape(values[0])
        grid_data = np.full(list(self.shape) + list(value_shape), np.nan, dtype=float)
        for value, index in zip(values, self.get_grid_indices()):
            try:
                grid_data[index] = value
            except (IndexError, ValueError):
                # index outside self.shape (e.g. shape given too small) or
                # this value's shape doesn't match the first one's -- skip
                # rather than crash a live reduction call over one bad/
                # unexpected cell.
                continue
        return grid_data

    def fill_count(self):
        """Return ``(filled, total, percent)`` -- how many of this grid's
        cells have at least one sample so far, out of the total
        ``prod(shape)``. Mirrors ``escape.storage.Grid.fill_count()``."""
        total = int(np.prod(self.shape))
        filled = len(set(self.get_grid_indices()))
        percent = (filled / total * 100.0) if total else 0.0
        return filled, total, percent

    def get_grid_specs(self):
        return {
            "shape": self.shape,
            "positions": self.positions,
            "grid_dimension_names": self.dimension_names,
        }

    def plot(self, stat="mean", axes=None, update_interval=0.5, **kwargs):
        """Live-updating 2D heatmap of ``getattr(self.stream, stat)()``,
        reshaped via :meth:`to_grid`. Only meaningful for a 2-D grid
        (``len(self.shape) == 2``).

        Repeated calls with the same *stat* update and return the same
        live plot (cached on this Grid) rather than creating a new one
        each time -- e.g. safe to call from ``plot=True`` on every
        reduction-method call.

        Parameters
        ----------
        stat : str
            Which Stream reduction method to display -- one of
            ``mean/std/median/sum/min/max/count`` (must be a method that
            returns one scalar per known step, i.e. not ``centerPerc``,
            which returns a pair per step).
        axes : matplotlib.axes.Axes, optional
        update_interval : float
            Seconds between redraws.
        **kwargs
            Forwarded to :class:`escape.stream.plots.GridPlot`.

        Returns
        -------
        escape.stream.plots.GridPlot
        """
        existing = self._live_plots.get(stat)
        if existing is not None:
            return existing
        if len(self.shape) != 2:
            raise ValueError(
                f"Grid.plot() only supports a 2-D grid, this one has shape {self.shape}"
            )
        gp = plots.GridPlot(self, stat=stat, axes=axes, update_interval=update_interval, **kwargs)
        gp.plot()
        gp.start(interval=update_interval)
        self._live_plots[stat] = gp
        return gp

    def __len__(self):
        return len(self.stream.scan._values)

    def __repr__(self):
        filled, total, percent = self.fill_count()
        dims = self.dimension_names if self.dimension_names is not None else []
        return f"<Grid shape={self.shape} dims={dims} filled={filled}/{total} ({percent:0.1f}%)>"


for _grid_method in _GRID_REDUCE_METHODS:
    setattr(Grid, _grid_method, _make_grid_stream_wrapper(_grid_method))


# ---------------------------------------------------------------------------
# ProcObj — lazy function evaluation over Stream operands
# ---------------------------------------------------------------------------

class ProcObj:
    def __init__(
        self,
        func,
        args=(),
        kwargs=None,
        returns_is_esc=None,
        returns_names=None,
        returns_units=None,
        scan=None,
        scanIndex=None,
        hold_last=False,
    ):
        if kwargs is None:
            kwargs = {}
        if returns_is_esc is None:
            returns_is_esc = [True]
        self.func = func
        self.args = list(args)
        self.kwargs = kwargs
        self.returns_is_esc = returns_is_esc
        self.returns_names = returns_names
        self.returns_units = returns_units
        self.args_is_esc = [isesc(a) for a in args]
        self.kwargs_is_esc = {k: isesc(v) for k, v in kwargs.items()}
        self.ret_values = None
        self._last_processed_eventId = None
        # Pulse that produced ret_values. A result is only valid for that
        # pulse, unless hold_last (running statistics -- see current_values).
        self._ret_eventId = None
        self.hold_last = hold_last
        self.children = None

        if scan is None:
            if scanIndex is not None:
                self.scan = self._escArgs()[scanIndex].scan.copy()
            else:
                self.scan = Scan()
        else:
            self.scan = scan

        self.eventWorker = self._resolveEventWorker()

    def _escArgs(self):
        return [a for a, ie in zip(self.args, self.args_is_esc) if ie]

    def _resolveEventWorker(self):
        esc_objs = self._escArgs() + [v for k, v in self.kwargs.items() if self.kwargs_is_esc[k]]
        if not esc_objs:
            return None
        workers = [obj._source.eventWorker for obj in esc_objs]
        assert all(w is workers[0] for w in workers), \
            "All Stream operands must share the same EventWorker."
        return workers[0]

    def createChildren(self):  # noqa: N802
        self.children = []
        for idx, isesc_ in enumerate(self.returns_is_esc):
            if isesc_:
                name = (self.returns_names or [])[idx] if self.returns_names else "none"
                unit = (self.returns_units or [])[idx] if self.returns_units else "none"
                self.children.append(
                    Stream(
                        source=ProcSource(
                            self,
                            name=name,
                            unit=unit,
                            eventWorker=self.eventWorker,
                            returnIndex=idx,
                        ),
                        scan=self.scan.copy(),
                    )
                )
        return self.children

    def getEventData(self):  # noqa: N802
        event = self.eventWorker.event
        eid = event.getEventId()
        if eid == self._last_processed_eventId:
            return False
        if self.hold_last and getattr(event, "group", 0) != self._event_group():
            # A stateful (running) statistic is fed only by its own delay
            # group's events: another group re-delivers older pulses.
            return False
        # A Param argument is read here, per event, so a change takes effect
        # from the next pulse on (see escape.storage.lineage.Param).
        args = [
            a._getEventData() if ie else (a.value if type(a) is Param else a)
            for a, ie in zip(self.args, self.args_is_esc)
        ]
        kwargs = {
            k: v._getEventData() if self.kwargs_is_esc[k] else (v.value if type(v) is Param else v)
            for k, v in self.kwargs.items()
        }
        self._last_processed_eventId = eid
        if any(a is None for a in args) or any(v is None for v in kwargs.values()):
            return False
        result = self.func(*args, **kwargs)
        self.ret_values = result if isinstance(result, tuple) else (result,)
        self._ret_eventId = eid
        return True

    def _event_group(self):
        return max((a._event_group() for a, ie in zip(self.args, self.args_is_esc) if ie), default=0)

    def current_values(self):
        """``ret_values`` if they were computed for the current pulse, else
        None -- a derived value exists only on pulses where all its inputs
        exist. With ``hold_last`` the last result is returned on every pulse
        instead (running statistics: ``a / a[mask].running_mean(50)`` needs
        the mean on pulses where ``a[mask]`` is None)."""
        if self.ret_values is None:
            return None
        if self.hold_last or self._ret_eventId == self.eventWorker.event.getEventId():
            return self.ret_values
        return None

    def updateChildren(self, caller):  # noqa: N802
        for child in self.children:
            if child._source is not caller:
                child._update()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def isesc(obj):
    return bool(getattr(obj, "_isesc", False))


def initStreamInstances(eventWorker=None):  # noqa: N802
    """Create a Stream for every channel currently available from the handler.

    Returns a namespace so you can access channels as attributes, e.g. ``ns.i0``.
    """
    if eventWorker is None:
        eventWorker = EventWorker()
    sources = eventWorker._eventHandler.get_all_source_ids()
    out = {sid: Stream(source=EventSource(sid, eventWorker)) for sid in sources}
    eventWorker.startEventLoop()
    return tools.Dict2obj(out)


def _resolve_eventworker(eventworker):
    return eventworker if eventworker is not None else get_default_eventworker()


def pulse_id(eventworker=None):
    """Module-level shorthand for ``eventworker.pulse_id`` -- a cached live
    Stream of each event's integer pulse ID.

    Uses the module-default EventWorker if *eventworker* is omitted
    (created on first use, see :func:`get_default_eventworker`).
    """
    return _resolve_eventworker(eventworker).pulse_id


def lab_time(eventworker=None):
    """Module-level shorthand for ``eventworker.lab_time`` -- a cached live
    Stream of each event's wall-clock time (seconds since epoch).

    Uses the module-default EventWorker if *eventworker* is omitted
    (created on first use, see :func:`get_default_eventworker`).
    """
    return _resolve_eventworker(eventworker).lab_time


# ---------------------------------------------------------------------------
# Digitize / binning utilities
# ---------------------------------------------------------------------------

def digitize(data, edges, side="left"):
    data = np.atleast_1d(data)
    edges = np.asarray(edges)
    assert (np.diff(edges) >= 0).all(), "edges must be monotonically increasing"
    indices = edges.searchsorted(data, side=side)
    indout = (indices == 0) | (indices == len(edges))
    edgelower = np.full_like(data, np.nan, dtype=float)
    edgeupper = np.full_like(data, np.nan, dtype=float)
    edgelower[~indout] = edges[indices[~indout] - 1]
    edgeupper[~indout] = edges[indices[~indout]]
    bincenter = (edgeupper + edgelower) / 2.0
    return np.squeeze(bincenter), np.squeeze(edgelower), np.squeeze(edgeupper)


def digitizeEsc(escdata, edges, side="left"):  # noqa: N802
    po = ProcObj(
        digitize,
        args=[escdata, edges],
        returns_is_esc=[True, True, True],
        returns_names=[
            f"{escdata.name}_bincenter",
            f"{escdata.name}_edgelower",
            f"{escdata.name}_edgeupper",
        ],
        returns_units=[escdata.unit] * 3,
        scan=escdata.scan,
    )
    return po.createChildren()


def digitizeScan(escdata, edges, side="left"):  # noqa: N802
    escdats = digitizeEsc(escdata, edges, side=side)
    if isinstance(edges, Param):  # tunable bins: steps follow the Param
        return BinScan(escdats, _BinState(edges))
    values = [
        (sum(edges[n : n + 2]) / 2.0, edges[n], edges[n + 1])
        for n in range(len(edges) - 1)
    ]
    return Scan(escdats, values=values)


def wrapFunc_singleOutput(func, name=None, unit=None, scan=None):  # noqa: N802
    name = name or "none"
    unit = unit or "none"

    def newFunc(*args, **kwargs):
        p = ProcObj(
            func,
            args=args,
            kwargs=kwargs,
            returns_is_esc=[True],
            returns_names=[name],
            returns_units=[unit],
            scan=Scan(),
        )
        return p.createChildren()[0]

    return newFunc


# ---------------------------------------------------------------------------
# Operator overloading on Stream
# ---------------------------------------------------------------------------

def _wrapOperatorJoin(func, symbol):
    def newFunc(*args):
        if any(_is_getter_like(a) for a in args):
            # A bare Detector/getter operand alongside a real Stream (e.g.
            # `some_stream + some_detector`) -- auto-wrap it via
            # from_getter() using the *other* operand's EventWorker (all
            # esc operands of one ProcObj must share one; see
            # ProcObj._resolveEventWorker). Plain numbers/arrays are left
            # untouched (see _is_getter_like) and keep working as ordinary
            # constants exactly as before.
            ew = next((a._source.eventWorker for a in args if isesc(a)), None)
            args = tuple(
                from_getter(a, eventworker=ew) if _is_getter_like(a) else a
                for a in args
            )
        names = [getattr(a, "name", type(a).__name__) for a in args]
        units = [getattr(a, "unit", "no unit") for a in args]
        sep = f" {symbol} "
        # Not necessarily args[0]: the reflected operators
        # (_wrapOperatorJoinReflected, e.g. `factor * stream`) call this
        # with the plain constant first and the Stream second.
        scan = next(a.scan for a in args if isesc(a))
        p = ProcObj(
            func,
            args=args,
            returns_is_esc=[True],
            returns_names=[("(" + sep.join(names) + ")")],
            returns_units=[("(" + sep.join(units) + ")")],
            scan=scan,
        )
        return p.createChildren()[0]
    return newFunc


def _wrapOperatorSingle(func, symbol):
    def newFunc(*args):
        name = args[0].name
        p = ProcObj(
            func,
            args=args,
            returns_is_esc=[True],
            returns_names=[f"({symbol} {name})"],
            returns_units=[f"({symbol} {args[0].unit})"],
            scan=args[0].scan,
        )
        return p.createChildren()[0]
    return newFunc


def _wrapOperatorJoinReflected(func, symbol):
    """``__r<op>__`` counterpart of :func:`_wrapOperatorJoin`, for
    ``<non-Stream> <op> <Stream>`` (e.g. ``factor * some_stream`` -- a
    plain ``float`` has no idea how to multiply by a ``Stream``, so Python
    falls back to ``Stream.__rmul__``). Reuses the same auto-wrap-a-getter/
    Detector-operand logic, just with the operands swapped back into the
    correct order (``a op b`` for ``b.__rop__(a)``) before delegating.
    """
    forward = _wrapOperatorJoin(func, symbol)

    def newFunc(self, other):
        return forward(other, self)

    return newFunc


_operatorsJoin = [
    (operator.add, "+"), (operator.truediv, "/"), (operator.floordiv, "//"),
    (operator.and_, "&"), (operator.xor, "^"), (operator.or_, "|"),
    (operator.pow, "**"), (operator.lshift, "<<"), (operator.mod, "%"),
    (operator.mul, "*"), (operator.rshift, ">>"), (operator.sub, "-"),
]

_operatorsCompare = [
    (operator.lt, "<"), (operator.le, "<="), (operator.eq, "=="),
    (operator.ne, "!="), (operator.ge, ">="), (operator.gt, ">"),
]

_operatorsSingle = [
    (operator.neg, "-"), (operator.pos, "pos"),
]

for _opJoin, _sym in _operatorsJoin:
    # .rstrip("_"): operator.and_/or_ are named with a trailing underscore
    # (avoiding the `and`/`or` keywords) -- f"__{'and_'}__" would silently
    # produce "__and___" (three trailing underscores), which Python's
    # operator dispatch never looks up, so `stream & other`/`stream | other`
    # would silently never call it. Every other name here has no trailing
    # underscore of its own, so rstrip is a no-op for them.
    _dunder = _opJoin.__name__.rstrip("_")
    setattr(Stream, f"__{_dunder}__", _wrapOperatorJoin(_opJoin, _sym))
    # Reflected counterpart -- e.g. `factor * stream` (a plain number/
    # getter/Detector on the LEFT) needs __rmul__; comparisons don't need
    # this (Python auto-reflects __lt__/__gt__ etc. on its own).
    setattr(Stream, f"__r{_dunder}__", _wrapOperatorJoinReflected(_opJoin, _sym))
for _opCmp, _sym in _operatorsCompare:
    setattr(Stream, f"__{_opCmp.__name__}__", _wrapOperatorJoin(_opCmp, _sym))
for _opSing, _sym in _operatorsSingle:
    setattr(Stream, f"__{_opSing.__name__}__", _wrapOperatorSingle(_opSing, _sym))

# ~stream uses logical NOT (not_ returns True/False) rather than bitwise invert
# so that i[~pump] works correctly when pump_on is a float 0.0/1.0 channel.
Stream.__invert__ = _wrapOperatorSingle(operator.not_, "not")
