"""Phase 4 — singing coach (offset vs rushing, pitch cents), any-meter grids, tempo/meter guesses, melody+key."""

from __future__ import annotations

import numpy as np
import pytest
from _fakefl import wired

from fl_assistant.bridge import CC_MAP, FLBridge
from fl_assistant.coach import (
    GRIDS,
    analyze_timing,
    choose_grid,
    coach_take,
    detect_notes,
    estimate_bpm_and_meter,
    estimate_key,
    extract_vocal_melody_and_key,
    parse_meter,
    plan_fix,
    yin_track,
)
from fl_assistant.realtime import RealtimeStudioAssistant

SR = 44100


def sing(events, sr=SR, cents=0.0, seed=0, noise_db=-70.0):
    """events: (start_s, dur_s, midi, amp). Harmonic 'voice' with 5 ms attack, 20 ms release."""
    rng = np.random.default_rng(seed)
    end = max(s + d for s, d, _, _ in events) + 0.5
    x = rng.normal(0, 10 ** (noise_db / 20), int(end * sr))
    for s, d, m, a in events:
        f = 440 * 2 ** ((m - 69 + cents / 100) / 12)
        n = int(d * sr)
        t = np.arange(n) / sr
        env = np.minimum(1, t / 0.005) * np.clip((d - t) / 0.02, 0, 1)
        ph = rng.uniform(0, 2 * np.pi)
        y = a * env * (np.sin(2 * np.pi * f * t + ph) + 0.5 * np.sin(4 * np.pi * f * t + ph) + 0.25 * np.sin(6 * np.pi * f * t + ph)) / 1.75
        i = int(s * sr)
        x[i : i + n] += y[: len(x) - i]
    return x


def eighths(n, start=1.0, bpm=120, shift=lambda k: 0.0, jitter_ms=3.0, seed=1, midi=lambda k: 60 + k % 5):
    rng = np.random.default_rng(seed)
    step = 60 / bpm / 2
    return [(start + k * step + shift(k) + rng.normal(0, jitter_ms / 1000), step * 0.8, midi(k), 0.5) for k in range(n)]


# ------------------------------------------------------------------------------------- meters & grids
@pytest.mark.parametrize("m,qpb,compound", [("4/4", 4, False), ("3/4", 3, False), ("6/8", 3, True), ("12/8", 6, True), ("5/4", 5, False), ("7/8", 3.5, False)])
def test_parse_meter(m, qpb, compound):
    pm = parse_meter(m)
    assert pm.quarters_per_bar == qpb and pm.compound is compound and str(pm) == m


def test_parse_meter_rejects_garbage():
    for bad in ("4/3", "x", "0/4", "40/4"):
        with pytest.raises(ValueError):
            parse_meter(bad)


def test_grid_choice_straight_vs_triplet():
    bpm, q = 100, 0.6
    straight = np.array([k * q / 2 for k in range(24)]) + 0.003
    triplet = np.array([k * q / 3 for k in range(24)]) + 0.003
    assert choose_grid(straight, bpm)[0] == "1/8"
    assert choose_grid(triplet, bpm)[0] == "1/8T"
    assert set(GRIDS) >= {"1/8", "1/16", "1/8T", "1/16T"}


# ------------------------------------------------------------------------------------- timing
def test_uniform_latency_offset_plus35ms_is_not_called_rushing():
    x = sing(eighths(32, shift=lambda k: 0.035))
    r = coach_take(x, SR, bpm=120, meter="4/4", start_s=1.0)
    t = r["timing"]
    assert abs(t["offset_ms"] - 35.0) <= 2.0
    assert t["rushing_bars"] == [] and t["dragging_bars"] == [] and t["residual_rms_ms"] < 8
    assert r["plan"]["primary"] == "clip_offset_nudge"
    assert r["plan"]["actions"][0]["shift_ms"] == pytest.approx(-35.0, abs=2.0)


def test_minus40ms_rushing_in_bar3_is_isolated():
    x = sing(eighths(32, shift=lambda k: -0.040 if 16 <= k < 24 else 0.0, jitter_ms=2.0))
    t = coach_take(x, SR, bpm=120, meter="4/4", start_s=1.0)["timing"]
    assert t["rushing_bars"] == [3] and t["dragging_bars"] == []
    assert abs(t["offset_ms"]) <= 6.0
    bar3 = next(b for b in t["bar_stats"] if b["bar"] == 3)
    assert bar3["mean_ms"] == pytest.approx(-40.0, abs=6.0) and bar3["notes"] == 8
    plan = plan_fix(t)
    assert plan["primary"] == "newtime" and plan["actions"][0]["rushing_bars"] == [3]


def test_dragging_bar_detected_in_3_4_triplets():
    bpm = 90
    q = 60 / bpm
    ev = [(1.0 + k * q / 3 + (0.045 if 9 <= k < 18 else 0.0), q / 3 * 0.75, 64, 0.5) for k in range(36)]
    t = analyze_timing([s for s, *_ in ev], bpm, "3/4", "1/8T", start_s=1.0)
    assert t["grid"] == "1/8T" and t["dragging_bars"] == [2]


def test_timing_input_validation():
    assert analyze_timing([0.1, 0.2], 120)["code"] == "TOO_FEW_NOTES"
    assert analyze_timing([0.1, 0.2, 0.3], float("nan"))["code"] == "INVALID_BPM"
    assert analyze_timing([0.1, 0.2, 0.3], 120, grid="1/7")["code"] == "INVALID_GRID"


def test_onset_detection_precision():
    ev = eighths(16, jitter_ms=0.0)
    notes = detect_notes(sing(ev), SR)
    got = np.array([n["start"] for n in notes])
    want = np.array([s for s, *_ in ev])
    assert len(got) == 16 and np.max(np.abs(got - want)) < 0.003


# ------------------------------------------------------------------------------------- pitch
def test_plus30_cents_sharp_is_measured_and_routed_to_newtone():
    ev = [(0.5 + k * 0.5, 0.4, 60 + [0, 2, 4, 5, 7, 9, 11, 12][k % 8], 0.5) for k in range(12)]
    r = coach_take(sing(ev, cents=30.0), SR, bpm=120)
    assert r["pitch"]["mean_cents"] == pytest.approx(30.0, abs=3.0)
    assert r["pitch"]["pct_mild"] == 100.0
    assert r["plan"]["primary"] == "newtone_or_pitcher"


def test_in_tune_take_keeps():
    ev = [(0.5 + k * 0.5, 0.4, 57 + (k % 5), 0.5) for k in range(12)]
    r = coach_take(sing(ev), SR, bpm=120)
    assert abs(r["pitch"]["mean_cents"]) < 3 and r["plan"]["primary"] == "keep_take"


def test_yin_accuracy_across_range():
    for f in (82.41, 220.0, 440.0, 880.0):
        t = np.arange(SR) / SR
        times, f0, conf = yin_track(0.5 * np.sin(2 * np.pi * f * t), SR)
        med = np.nanmedian(f0)
        assert abs(1200 * np.log2(med / f)) < 2.0


def test_many_problems_mean_rerecord():
    timing = {"ok": True, "pct_notes_off": 45.0, "rushing_bars": [1, 2], "dragging_bars": [3], "bar_stats": [{}] * 4,
              "offset_ms": 0, "residual_rms_ms": 50, "drift_ms_per_min": 0}
    plan = plan_fix(timing, {"ok": True, "pct_off": 10, "pct_mild": 10, "mean_abs_cents": 12, "mean_cents": 3})
    assert plan["primary"] == "punch_in_rerecord" and plan["actions"][0]["bars"] == [1, 2, 3]
    plan2 = plan_fix({"ok": True, "pct_notes_off": 0, "rushing_bars": [], "dragging_bars": [], "bar_stats": [{}],
                      "offset_ms": 2, "residual_rms_ms": 3, "drift_ms_per_min": 0},
                     {"ok": True, "pct_off": 60, "pct_mild": 20, "mean_abs_cents": 55, "mean_cents": 50})
    assert plan2["primary"] == "punch_in_rerecord"


# ------------------------------------------------------------------------------------- tempo & meter (a-cappella)
def _accent_track(pattern, bars=8, tatum=0.25):
    ev, k = [], 0
    for _ in range(bars):
        for a in pattern:
            ev.append((0.3 + k * tatum, 0.12, 64, a))
            k += 1
    return sing(ev)


@pytest.mark.parametrize(
    "meter,pattern",
    [("3/4", [1, .25, .6, .25, .6, .25]), ("6/8", [1, .25, .25, .65, .25, .25]), ("4/4", [1, .25, .6, .25, .8, .25, .6, .25]),
     ("12/8", [1, .25, .25, .6, .25, .25, .85, .25, .25, .6, .25, .25])],
)
def test_estimate_bpm_and_meter_top2(meter, pattern):
    est = estimate_bpm_and_meter(_accent_track(pattern), SR)
    assert est["ok"] and len(est["candidates"]) == 2
    top = est["candidates"][0]
    if meter == "12/8":
        # 12/8 is two bars of 6/8: inherently ambiguous, so it must be in the top-2 together with 6/8.
        assert {c["meter"] for c in est["candidates"]} == {"6/8", "12/8"}
        top = next(c for c in est["candidates"] if c["meter"] == "12/8")
    else:
        assert top["meter"] == meter
    assert top["bpm"] == pytest.approx(120.0, abs=2.0)
    if parse_meter(meter).compound:
        assert top["felt_bpm"] == pytest.approx(80.0, abs=1.5)


def test_estimate_needs_material():
    assert estimate_bpm_and_meter(np.zeros(SR), SR)["ok"] is False


# ------------------------------------------------------------------------------------- melody & key
C_MAJOR = [(60, 1), (62, 1), (64, 1), (65, 1), (67, 2), (64, 1), (60, 2), (67, 1), (72, 2), (71, 1), (69, 1), (67, 1), (65, 1), (64, 1), (62, 1), (60, 4)]


def _melody_audio(mel, bpm=120, start_beat=1.0):
    q = 60 / bpm
    ev, b = [], start_beat
    for m, d in mel:
        ev.append((b * q, d * q - 0.06, m, 0.5))
        b += d
    return sing(ev)


def test_extract_c_major_melody_exact_notes_and_beats():
    res = extract_vocal_melody_and_key(_melody_audio(C_MAJOR), SR, bpm=120)
    assert res["ok"] and res["key"] == "C major"
    assert res["scale"] == ["C", "D", "E", "F", "G", "A", "B"]
    assert [n["midi"] for n in res["notes"]] == [m for m, _ in C_MAJOR]
    beats = np.cumsum([1.0] + [d for _, d in C_MAJOR[:-1]])
    assert [n["start_beat"] for n in res["notes"]] == pytest.approx(list(beats), abs=0.01)
    assert res["notes"][0]["note_name"] == "C4" and res["notes"][4]["duration_beats"] == pytest.approx(2.0, abs=0.26)
    assert res["diatonic_chords"] == ["C", "Dm", "Em", "F", "G", "Am", "Bdim"]
    assert "C major" in res["harmony_hint"]


def test_extract_a_minor_and_tempo_estimate_fallback():
    a_minor = [(57, 2), (60, 1), (64, 1), (62, 1), (60, 1), (59, 1), (57, 1), (64, 2), (65, 1), (64, 1), (62, 1), (60, 1), (59, 1), (56, 1), (57, 4)]
    res = extract_vocal_melody_and_key(_melody_audio(a_minor), SR, bpm=120)
    assert res["key"] == "A minor"
    res2 = extract_vocal_melody_and_key(_melody_audio(C_MAJOR), SR)  # no BPM given
    assert res2["ok"] and "tempo_note" in res2


def test_estimate_key_profiles():
    h = np.zeros(12)
    h[[0, 4, 7]] = [5, 3, 3]
    assert estimate_key(h)["key"] == "C major"
    assert estimate_key(np.zeros(12))["ok"] is False


# ------------------------------------------------------------------------------------- replay
def test_replay_via_cc_bridge_and_via_daemon(monkeypatch):
    sent = []
    br = FLBridge(sender=lambda p, d: sent.append(((d >> 8) & 0x7F, (d >> 16) & 0x7F)) or {"ok": True},
                  port_lister=lambda: {"inputs": [], "outputs": [{"id": 1, "name": "FLA-Cmd"}]})
    rt = RealtimeStudioAssistant(br, brief_fn=lambda: {"ready": True, "next_fix": ""})
    for phrase in ("replay", "play it back", "play from the start", "from the top"):
        sent.clear()
        r = rt.handle_utterance(phrase)
        assert r["intent"] == "replay" and sent == [(CC_MAP["song_pos"], 0), (CC_MAP["play"], 127)]
    d, fl, link = wired(monkeypatch)
    d.ping()
    r = RealtimeStudioAssistant(d, brief_fn=lambda: {"ready": True, "next_fix": ""}).handle_utterance("replay")
    assert r["ok"] and r["data"]["via"] == "sysex_v2" and fl.playing is True


def test_touching_legato_notes_are_split_by_reattack():
    # each note ends exactly where the next begins (no silence): energy dips then re-attacks
    ev = [(0.5 + k * 0.25, 0.25, 60 + (k % 3), 0.5) for k in range(8)]
    notes = detect_notes(sing(ev), SR)
    got = np.array([n["start"] for n in notes])
    assert len(got) == 8 and np.max(np.abs(got - np.array([s for s, *_ in ev]))) < 0.004
