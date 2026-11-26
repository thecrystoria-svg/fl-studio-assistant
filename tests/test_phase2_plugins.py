"""Phase 2 — plugin discovery, display-string calibration, semantic maps, slot verification, cache."""

from __future__ import annotations

import json
import math

import pytest
from _fakefl import wired

from fl_assistant.plugin_maps import (
    PLUGIN_MAPS,
    Curve,
    PluginCache,
    SemanticPluginController,
    approximate_norm,
    calibrate,
    canonical_plugin,
    find_spec,
    map_summary,
    parse_display,
    resolve_param,
)


@pytest.mark.parametrize(
    "text,val",
    [("300 Hz", 300.0), ("1.20 kHz", 1200.0), ("-3.0 dB", -3.0), ("+2.5dB", 2.5), ("120 ms", 120.0), ("1.5 s", 1500.0),
     ("50%", 50.0), ("Off", 0.0), ("On", 1.0), ("Merged", -100.0), ("12,5 dB", 12.5), ("-inf dB", -math.inf)],
)
def test_parse_display(text, val):
    assert parse_display(text) == val


def test_parse_display_garbage():
    assert parse_display("") is None and parse_display("Sine") is None


def _log_hz(n: float) -> str:
    return f"{20.0 * (1000.0 ** n):.0f} Hz"


def _db(n: float) -> str:
    return f"{-18 + 36 * n:.1f} dB"


def test_calibrate_log_frequency():
    r = calibrate(_log_hz, 300.0, tol=0.5)
    assert r["ok"] and abs(r["value"] - 300.0) <= 1.0 and r["display"].endswith("Hz")
    assert abs(r["norm"] - math.log(15) / math.log(1000)) < 0.002


def test_calibrate_linear_db_and_inverted_curve():
    r = calibrate(_db, -3.0, tol=0.05)
    assert r["ok"] and abs(r["value"] + 3.0) <= 0.05
    inv = calibrate(lambda n: f"{100 - 200 * n:.0f}%", -100.0)
    assert inv["ok"] and inv["norm"] > 0.99  # direction detected from endpoints


def test_calibrate_clamps_out_of_range_targets():
    r = calibrate(_db, 40.0)
    assert r["ok"] and r["clamped"] is True and r["value"] == 18.0


def test_calibrate_rejects_bad_inputs():
    assert calibrate(_db, float("nan"))["code"] == "INVALID_VALUE"
    assert calibrate(lambda n: "Sine", 1.0)["code"] == "UNPARSEABLE_DISPLAY"


def test_curves_roundtrip():
    c = Curve("log", 20.0, 20000.0)
    assert abs(c.to_value(c.to_norm(300.0)) - 300.0) < 1e-6
    assert c.to_norm(5.0) == 0.0 and c.to_norm(1e9) == 1.0


def test_all_five_plugins_mapped():
    names = {m["plugin"] for m in map_summary()}
    assert names == {"Fruity Parametric EQ 2", "Fruity Limiter", "Maximus", "Fruity Reeverb 2", "WaveShaper"}
    assert canonical_plugin("Fruity parametric EQ 2") == "Fruity Parametric EQ 2"
    assert canonical_plugin("Maximus") == "Maximus" and canonical_plugin("Fruity Reeverb 2") == "Fruity Reeverb 2"
    assert canonical_plugin("Serum") is None
    assert find_spec("Fruity Parametric EQ 2", "band7_gain") is not None


EQ_NAMES = [f"Band {b} {k}" for b in range(1, 8) for k in ("level", "freq", "width")]


def test_resolve_param_by_real_names_and_slot_verification():
    dump = {"plugin": "Fruity parametric EQ 2", "params": [{"index": i, "name": n} for i, n in enumerate(EQ_NAMES)]}
    r = resolve_param(dump, "Fruity Parametric EQ 2", "band2_freq")
    assert r["ok"] and r["param"] == EQ_NAMES.index("Band 2 freq")
    assert resolve_param({"plugin": "Fruity Limiter", "params": []}, "Fruity Parametric EQ 2", "band2_freq")["code"] == "WRONG_PLUGIN"
    assert resolve_param(dump, "Fruity Parametric EQ 2", "band9_freq")["code"] == "UNKNOWN_PARAM"
    assert resolve_param({"plugin": "Fruity parametric EQ 2", "params": [{"index": 0, "name": "zzz"}]},
                         "Fruity Parametric EQ 2", "band1_gain")["code"] == "PARAM_NOT_FOUND"


def _eq_fmt(p: int, v: float) -> str:
    kind = EQ_NAMES[p].split()[-1]
    return _log_hz(v) if kind == "freq" else (_db(v) if kind == "level" else f"{v:.2f}")


def test_end_to_end_eq_cut_300hz_minus3db_through_real_script(monkeypatch):
    d, fl, link = wired(monkeypatch)
    fl.add_plugin(3, 1, "Fruity parametric EQ 2", EQ_NAMES, _eq_fmt)
    before = dict(fl.slots[(3, 1)]["values"])
    ctl = SemanticPluginController(d)
    disc = ctl.discover("mixer", 3, 1)
    assert disc["ok"] and disc["known_as"] == "Fruity Parametric EQ 2" and "band2_freq" in disc["semantic_keys"]
    r = ctl.eq_band(3, 1, 2, freq_hz=300.0, gain_db=-3.0)
    assert r["ok"] is True, r
    vals = fl.slots[(3, 1)]["values"]
    assert parse_display(_eq_fmt(EQ_NAMES.index("Band 2 freq"), vals[EQ_NAMES.index("Band 2 freq")])) == pytest.approx(300, abs=1)
    assert parse_display(_eq_fmt(EQ_NAMES.index("Band 2 level"), vals[EQ_NAMES.index("Band 2 level")])) == pytest.approx(-3.0, abs=0.06)
    changed = {k for k in vals if vals[k] != before[k]}
    assert changed == {EQ_NAMES.index("Band 2 freq"), EQ_NAMES.index("Band 2 level")}  # probing left nothing else changed
    assert all(s["approximate"] is False for s in r["steps"])
    cached = PluginCache().load("Fruity Parametric EQ 2")
    assert cached and cached["param_count"] == 21


def test_wrong_plugin_in_slot_is_refused(monkeypatch):
    d, fl, link = wired(monkeypatch)
    fl.add_plugin(3, 1, "Fruity Limiter", ["Gain", "Ceiling"], lambda p, v: f"{v:.2f}")
    r = SemanticPluginController(d).eq_band(3, 1, 2, freq_hz=300.0)
    assert r["ok"] is False and r["code"] == "WRONG_PLUGIN"
    assert fl.slots[(3, 1)]["values"] == {0: 0.5, 1: 0.5}


def test_fallback_when_display_api_missing_is_flagged(monkeypatch):
    d, fl, link = wired(monkeypatch, display_api=False)
    fl.add_plugin(0, 2, "Maximus", ["Low band stereo separation", "Master ceiling"], lambda p, v: "")
    r = SemanticPluginController(d).maximus_low_mono(0, 2, on=True)
    assert r["ok"] is True and r["approximate"] is True and r["norm"] == 0.0
    assert "note" in r


def test_fallback_can_be_refused(monkeypatch):
    d, fl, link = wired(monkeypatch, display_api=False)
    fl.add_plugin(0, 2, "Fruity Limiter", ["Gain", "Ceiling"], lambda p, v: "")
    r = SemanticPluginController(d).set("mixer", 0, 2, "Fruity Limiter", "ceiling", -1.0, allow_approximate=False)
    assert r["ok"] is False and r["code"] == "API_UNAVAILABLE"


def test_semantic_rejects_non_finite_and_unknown(monkeypatch):
    d, fl, link = wired(monkeypatch)
    ctl = SemanticPluginController(d)
    assert ctl.set("mixer", 0, 0, "Maximus", "master_ceiling", float("inf"))["code"] == "INVALID_VALUE"
    assert ctl.set("mixer", 0, 0, "Serum", "x", 1.0)["code"] == "UNKNOWN_PLUGIN"


def test_reeverb_predelay_and_limiter_ceiling(monkeypatch):
    d, fl, link = wired(monkeypatch)
    fl.add_plugin(1, 0, "Fruity Reeverb 2", ["Pre-delay", "Decay", "Wet"], lambda p, v: f"{v * 500:.0f} ms" if p == 0 else f"{v * 100:.0f}%")
    fl.add_plugin(1, 1, "Fruity Limiter", ["Gain", "Ceiling", "Release"], lambda p, v: f"{-24 + 24 * v:.1f} dB")
    ctl = SemanticPluginController(d)
    r1 = ctl.reeverb_predelay(1, 0, 31.25)
    r2 = ctl.limiter_ceiling(1, 1, -1.0)
    assert r1["ok"] and abs(parse_display(r1["display"]) - 31.25) <= 1
    assert r2["ok"] and r2["display"] == "-1.0 dB"


def test_cache_is_written_via_safeio_into_app_data(tmp_path):
    c = PluginCache()
    p = c.save("Maximus", {"x": 1})
    assert str(p).startswith(str(tmp_path / "_fla_data")) and json.loads(p.read_text())["x"] == 1


def test_approximate_norm_without_curve():
    spec = find_spec("Fruity Parametric EQ 2", "band1_width")
    assert approximate_norm(spec, 0.5)["code"] == "NO_FALLBACK"
    assert set(PLUGIN_MAPS) and approximate_norm(find_spec("Fruity Limiter", "ceiling"), -12.0)["norm"] == 0.5
