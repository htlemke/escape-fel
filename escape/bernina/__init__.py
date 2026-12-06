"""Bernina (SwissFEL) diffractometer and detector calculations on hklforge.

What is specific to the Bernina instrument, so that eco (on the beamline)
and the bernina-scripts prep apps (Binder, browser) compute the same thing:

- :mod:`.geometry` - You's six-circle geometry in the SwissFEL frame
  (``GEOMETRY``), frames, units, directions as people write them;
- :mod:`.diffraction` - a ``Sample`` from cell and orientations, solution
  tables, two reflections, reflection/reachability tables, what the detector
  sees, the 3D page's message;
- :mod:`.recspace` - the same in the form eco's ``RecSpace`` keeps a crystal
  (reflections with positions, UB fits, diffcalc-style constraint dicts);
- :mod:`.detectors` - JUNGFRAU faces and module layouts (JF01T03, JF07T32);
- :mod:`.detector_view` - a detector face mapped to hkl, Brillouin zones,
  powder rings, rods, exit angles (and a matplotlib drawing of it);
- :mod:`.otti` - the THC lid's detector arm; :mod:`.thc` - what the THC's
  in-vacuum detector and Be window let through (gamma, delta);
- :mod:`.crystal`, :mod:`.grazing` - crystal setup checks (systems, space
  groups, CIF) and grazing incidence (critical angle, depth, footprint);
- :mod:`.apps.reflections` - the interactive reflections app (ipywidgets,
  bernina-scripts' on Binder; eco opens it linked to a recspace crystal);
- ``diffraction.viewer_page`` / ``diffraction.view_message`` - the 3D view
  of the diffractometer and reciprocal space: hklforge's page
  (``hklforge.view``) with the Bernina geometry, messages in the lab frame;
- ``VIEWER_HTML`` - the earlier, You-only three.js page (messages from
  ``diffraction.view_payload``, UB in You's frame), kept for eco versions
  that still use it.

General crystallography (space groups, CIF, structure factors, reflection
groups) and the angle solver are hklforge's (``hklforge.crystal``,
``hklforge.Diffractometer``). Needs numpy, pandas and hklforge only - not
the rest of escape - so it also runs in a browser.
"""
from pathlib import Path

VIEWER_HTML = Path(__file__).with_name("diffractometer_3d.html")
