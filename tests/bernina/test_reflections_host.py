"""The reflections app linked to a host (eco's recspace on the beamline):
starts from the host's crystal, takes live values, writes back on confirm."""
import json

import numpy as np
import pytest

pytest.importorskip("ipywidgets")
import matplotlib

matplotlib.use("Agg")

from escape.bernina import diffraction as dif
from escape.bernina.apps.reflections import SEL_CONFIG, ReflectionsApp, ReflectionsHost

JF01 = next(k for k in dif.DETECTOR_PRESETS if k.startswith("JF01") and "turned" not in k)


class FakeHost(ReflectionsHost):
    title = "gps.recspace.sto"
    current_parts = ("energy", "angles", "detector", "distance")

    def __init__(self, preset="thc"):
        self.preset = preset
        self.written = []
        self.now = {"energy": 8000.0, "angles": dict(mu=0, eta=12.5, chi=90, phi=3, gamma=1, delta=40),
                    "detector": JF01, "distance": 123.0}

    def config(self):
        cfg = {"sample": {"uc_a": 3.905, "uc_b": 3.905, "uc_c": 3.905, "uc_alpha": 90.0, "uc_beta": 90.0,
                          "uc_gamma": 90.0, "space_group": "Pm-3m", "surface_normal": "(0,0,1)",
                          "reference": "(1,0,0)", "orientations": "(0,0,1) > up\n(1,0,0) > beam",
                          "mount": "0 0 90 0"},
               "hkl": {"h": 1.0, "k": 0.0, "l": 3.0}, "energy": 9500.0,
               "tools": {"detector": JF01, "distance": 250.0}, "notes": ["from the test"]}
        if self.preset:
            cfg["preset"] = self.preset
        return cfg

    def current(self, parts):
        return {p: self.now.get(p) for p in parts}

    def changes(self, state):
        return [] if state["cell"]["a"] == 3.905 else [f"a: 3.905 -> {state['cell']['a']}"]

    def write(self, state):
        self.written.append(state)
        return "written"


@pytest.fixture
def host():
    return FakeHost()


def test_starts_from_the_host(host):
    app = ReflectionsApp(host=host)
    assert app.ctrl["uc_a"].value == 3.905 and app.ctrl["mount"].value == "0 0 90 0"
    assert app.hkl() == [1.0, 0.0, 3.0] and app.energy() == 9500.0
    assert app.d_preset.value == JF01 and app.d_dist.value == 250.0
    # no constraints of the host's own: the setup it names
    assert app.constraints() == {"mu": 0.0, "chi": 90.0, "phi": 0.0}
    assert app.filters["delta"][0].value == "45"
    assert "gps.recspace.sto" in app.host_msg.value and "from the test" in app.host_msg.value
    # the orientations hold at chi = 90: (001) is up there, (100) along the beam
    R = dif.GEOMETRY.sample_matrix(dict(chi=90))
    for hkl, lab in (([0, 0, 1], [0, 1, 0]), ([1, 0, 0], [0, 0, 1])):
        q = R @ app.sample.UB @ hkl
        assert np.allclose(q / np.linalg.norm(q), lab, atol=1e-12)
    assert app.energy_now.layout.display == "flex" and app.d_now.layout.display == "flex"


def test_without_a_host_nothing_changes():
    app = ReflectionsApp()
    assert app.host is None and app.energy_now.layout.display == "none"
    assert app.ctrl["mount"].value == "0 0 0 0"


def test_old_config_means_all_angles_zero(host):
    app = ReflectionsApp(host=host)
    app.apply_config({"sample": {"orientations": "(0,0,1) > x+\n(1,0,0) > beam"}})
    assert app.ctrl["mount"].value == "0 0 0 0"


def test_current_state(host):
    app = ReflectionsApp(host=host)
    app.to_current(("energy",))
    assert app.energy() == 8000.0 and app.ctrl["eta"].value == 0.0
    app.host_now.click()
    assert app.ctrl["eta"].value == 12.5 and app.ctrl["delta"].value == 40.0
    assert app.d_dist.value == 123.0 and app.selected == SEL_CONFIG
    host.now["energy"] = None
    app.energy_now.click()
    assert "not available: energy" in app.host_msg.value


def test_write_only_after_confirm(host):
    app = ReflectionsApp(host=host)
    app.host_write.click()
    assert app.host_confirm_box.layout.display == "flex" and app.host_confirm.disabled
    assert "nothing would change" in app.host_changes.value
    app.ctrl["uc_a"].value = 3.91
    app.host_write.click()
    assert "3.905 -&gt; 3.91" in app.host_changes.value and not app.host_confirm.disabled
    assert host.written == []
    # changed after the list was shown: shown again, not written
    app.ctrl["uc_a"].value = 3.92
    app.host_confirm.click()
    assert host.written == [] and "changed since" in app.host_changes.value
    app.host_confirm.click()
    (state,) = host.written
    assert state["cell"]["a"] == 3.92 and state["mount"]["chi"] == 90.0
    assert np.allclose(state["UB"], app.sample.UB) and state["with_constraints"] is False
    assert app.host_confirm_box.layout.display == "none" and "written" in app.host_msg.value


def test_cancel_writes_nothing(host):
    app = ReflectionsApp(host=host)
    app.ctrl["uc_a"].value = 3.91
    app.host_write.click()
    app.host_cancel.click()
    app.host_confirm.click()
    assert host.written == []


def test_browser_memory_does_not_replace_the_host(host):
    app = ReflectionsApp(host=host)
    app.state_from_view.value = json.dumps({"state": {"energy": 7000.0, "hkl": {"h": 2.0}}})
    assert app.energy() == 9500.0 and app.hkl()[0] == 1.0
    assert app.restore_box.layout.display == "none"


def test_sample_mount_parsing():
    assert dif.parse_mount("0 0 90 0") == {"mu": 0.0, "eta": 0.0, "chi": 90.0, "phi": 0.0}
    assert dif.parse_mount("0, 0, 0, 0") is None and dif.parse_mount("") is None
    with pytest.raises(ValueError):
        dif.parse_mount("0 90")
