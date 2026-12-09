"""A channel may carry more than one alias.

The same detector can belong to two devices - a Jungfrau that is both the
diffractometer's and the robot's, for instance - and each of them names it.
The parse-time mapping used to be ``{channel: alias}``, so the second
definition silently replaced the first and one of the two devices had no
such array in the parsed data, with nothing to say why.

DataSet has always handled the list form (it appends the raw array once per
name, and _dedupe_array_for_alias handles storing one source under two
names); only this mapping collapsed them.
"""

import pytest

from escape.swissfel.parse import (
    ALIAS_CHANNELTYPES,
    add_alias,
    merge_alias_entries,
    merge_alias_mapping,
)


def _entry(channel, alias, channeltype="JF"):
    return {"channel": channel, "alias": alias, "channeltype": channeltype}


def test_two_devices_naming_one_channel_both_survive():
    mapping = {}
    merge_alias_entries(
        mapping,
        [
            _entry("JF01T03V01:roi_intensities", "xrd.det_diff.intensity_roi"),
            _entry("JF01T03V01:roi_intensities", "rob.jf.intensity_roi"),
        ],
    )
    assert mapping["JF01T03V01:roi_intensities"] == [
        "xrd.det_diff.intensity_roi",
        "rob.jf.intensity_roi",
    ]


def test_order_is_the_order_the_names_were_defined_in():
    mapping = {}
    for alias in ("first", "second", "third"):
        add_alias(mapping, "CH", alias)
    assert mapping["CH"] == ["first", "second", "third"]


def test_the_same_name_twice_is_recorded_once():
    """Two sources (namespace_aliases and aliases.json) normally carry the
    same definitions; merging both must not duplicate every name."""
    mapping = {}
    entries = [_entry("CH", "dev.value")]
    merge_alias_entries(mapping, entries)
    merge_alias_entries(mapping, entries)
    assert mapping["CH"] == ["dev.value"]


def test_only_channeltypes_that_become_arrays_are_taken():
    mapping = {}
    merge_alias_entries(
        mapping,
        [
            _entry("CH:BS", "a", "BS"),
            _entry("CH:CAM", "b", "BSCAM"),
            _entry("CH:JF", "c", "JF"),
            _entry("CH:CA", "d", "CA"),
            {"channel": "CH:NONE", "alias": "e"},  # no channeltype at all
        ],
    )
    assert set(mapping) == {"CH:BS", "CH:CAM", "CH:JF"}
    assert "CA" not in ALIAS_CHANNELTYPES


def test_a_callers_mapping_merges_instead_of_replacing():
    """alias_mappings passed by the caller used to overwrite what the files
    said; it should add a name, not drop the file's."""
    mapping = {}
    merge_alias_entries(mapping, [_entry("CH", "from.file")])
    merge_alias_mapping(mapping, {"CH": "from.caller"})
    assert mapping["CH"] == ["from.file", "from.caller"]


def test_a_callers_mapping_may_use_a_string_or_a_list():
    mapping = {}
    merge_alias_mapping(mapping, {"A": "one", "B": ["two", "three"], "C": ("four",)})
    assert mapping == {"A": ["one"], "B": ["two", "three"], "C": ["four"]}


def test_empty_and_missing_inputs_are_harmless():
    mapping = {}
    merge_alias_entries(mapping, None)
    merge_alias_entries(mapping, [])
    merge_alias_mapping(mapping, None)
    merge_alias_mapping(mapping, {})
    assert mapping == {}


def test_dataset_appends_one_array_per_name():
    """The downstream half, so the two stay honest about each other: DataSet
    reads the list form and registers the raw array under every name."""
    escape = pytest.importorskip("escape")
    import numpy as np

    raw = escape.Array(
        data=np.arange(6.0), index=np.arange(6), step_lengths=[6], parameter={}
    )
    ds = escape.DataSet(
        {"CH": raw}, alias_mappings={"CH": ["dev_one.value", "dev_two.value"]}
    )
    assert "dev_one.value" in ds.__dict__ or hasattr(ds, "dev_one")
    names = [n for n in ("dev_one.value", "dev_two.value")]
    for n in names:
        parts = n.split(".")
        obj = ds
        for part in parts:
            obj = getattr(obj, part)
        assert obj is not None
