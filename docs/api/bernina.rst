Bernina diffractometer
======================

``escape.bernina`` holds the calculations specific to the Bernina
endstation's diffractometer and detectors, on top of
`hklforge <https://github.com/swissfel/hklforge>`_ (the angle solver and
general crystallography). eco uses them on the beamline and the
bernina-scripts prep apps on Binder and in the browser. It is an opt-in
subpackage that needs numpy, pandas and hklforge only, not escape's data
stack: ``pip install "escape-fel[bernina]"``.

.. code-block:: python

   from escape.bernina import diffraction as dif

   s = dif.Sample({"a": 5.431, "b": 5.431, "c": 5.431, "alpha": 90, "beta": 90, "gamma": 90},
                  [((0, 0, 1), (0, 1, 0)), ((1, 0, 0), (0, 0, 1))])   # (hkl) > lab direction
   s.solve((1, 1, 1), 9000, {"mu": 0, "gamma": 0, "phi": 0})          # every solution, as a table

.. automodule:: escape.bernina

.. automodule:: escape.bernina.geometry
   :members:

.. automodule:: escape.bernina.diffraction
   :members:

.. automodule:: escape.bernina.recspace
   :members:

.. automodule:: escape.bernina.detectors
   :members:

.. automodule:: escape.bernina.detector_view
   :members:

.. automodule:: escape.bernina.otti
   :members:

.. automodule:: escape.bernina.thc
   :members: aperture_check, APERTURES

.. automodule:: escape.bernina.crystal
   :members:

.. automodule:: escape.bernina.grazing
   :members:

The reflections app
-------------------

The interactive diffraction calculator of bernina-scripts (on Binder and in
the browser) is ``escape.bernina.apps.reflections``, so that eco can open the
same app on the beamline. In a notebook:

.. code-block:: python

   from escape.bernina.apps.reflections import ReflectionsApp

   ReflectionsApp().ui

Linked to a crystal kept elsewhere, ``ReflectionsApp(host=...)`` starts from
the host's sample and constraints, has "current" buttons for the live
energy, angles and detector, and writes the sample back after a confirm
(``ReflectionsHost`` lists what a host provides; eco's
``crystal.widget_reflections()`` is one). Orientation lines hold at the
*mount angles* (``Sample(..., mount=...)``), e.g. chi = 90 on a surface
diffractometer, where "(0,0,1) > up" then means what it says.

.. automodule:: escape.bernina.apps.reflections
   :members: ReflectionsApp, ReflectionsHost

.. automodule:: escape.bernina.rebin
   :members: Grid, FixedBinner, StreamBinner, scan_grid, detector_pixels, jungfrau_pixels,
             shot_geometry, pixel_corrections, pixel_coordinates, poni_to_frame, frame_to_poni,
             poni_pixels, poni_geometry, read_poni
