"""Any-meter singing coach: timing (latency offset vs rushing/dragging), pitch (cents), fix planner,
a-cappella tempo/meter estimation, and melody + key extraction for accompaniment.

Pure numpy/scipy. Conventions: ``bpm`` is FL's quarter-note tempo; beats/grids are in quarter notes.

Timing model
------------
For every detected note onset ``t_i`` the deviation to the nearest grid line is ``d_i``. A robust (Huber)
line ``d = a + b*(t - t_mid)`` is fitted: ``a`` is the uniform offset (driver/recording latency that a clip
nudge fixes), ``b`` is drift (tempo mismatch), and the residual ``r_i`` is human timing. Bars whose mean
residual is below -25 ms are "rushing", above +25 ms "dragging".
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
GRIDS = {"1/4": 1.0, "1/8": 0.5, "1/16": 0.25, "1/4T": 2.0 / 3.0, "1/8T": 1.0 / 3.0, "1/16T": 1.0 / 6.0}
METERS = {"4/4": (4, 4), "3/4": (3, 4), "6/8": (6, 8), "12/8": (12, 8), "5/4": (5, 4), "7/8": (7, 8), "2/4": (2, 4)}
RUSH_MS = 25.0
NOTE_OFF_MS = 30.0
CENTS_MILD = 15.0
CENTS_OFF = 35.0


# --------------------------------------------------------------------------------------- meters & grids
@dataclass(frozen=True)
class Meter:
    num: int
    den: int

    @property
    def compound(self) -> bool:
        return self.den == 8 and self.num % 3 == 0 and self.num > 3

    @property
    def quarters_per_bar(self) -> float:
        return self.num * 4.0 / self.den

    @property
    def felt_beat_quarters(self) -> float:
        return 1.5 if self.compound else 4.0 / self.den

    def __str__(self) -> str:
        return f"{self.num}/{self.den}"


def parse_meter(text: str | Meter) -> Meter:
    if isinstance(text, Meter):
        return text
    t = str(text).strip()
    if t in METERS:
        return Meter(*METERS[t])
    try:
        n, d = (int(x) for x in t.split("/"))
    except ValueError as exc:
        raise ValueError(f"Unsupported meter '{text}'.") from exc
    if n < 1 or n > 32 or d not in (2, 4, 8, 16):
        raise ValueError(f"Unsupported meter '{text}'.")
    return Meter(n, d)


def default_grid(meter: Meter) -> str:
    return "1/8" if meter.compound else "1/8"


def grid_times(bpm: float, meter: str | Meter, grid: str, duration_s: float, start_s: float = 0.0) -> np.ndarray:
    step = GRIDS[grid] * 60.0 / bpm
    return start_s + np.arange(0, max(0.0, duration_s - start_s) + 1e-9, step)


# --------------------------------------------------------------------------------------- helpers
def _mono(audio: np.ndarray) -> np.ndarray:
    a = np.asarray(audio, dtype=np.float64)
    return a.mean(axis=1) if a.ndim == 2 else a


def load_audio(src: Any, sr: int | None = None) -> tuple[np.ndarray, int]:
    if isinstance(src, (str, Path)):
        from .analyzer import _read_wav

        a, fs = _read_wav(Path(src))
        return _mono(a), fs
    if sr is None:
        raise ValueError("sample rate required for raw audio")
    return _mono(src), int(sr)


def midi_to_name(m: int) -> str:
    return f"{NOTE_NAMES[m % 12]}{m // 12 - 1}"


def hz_to_midi(f: np.ndarray | float) -> np.ndarray | float:
    return 69.0 + 12.0 * np.log2(np.asarray(f) / 440.0)


# --------------------------------------------------------------------------------------- onsets / notes
def detect_notes(x: np.ndarray, sr: int, min_note_s: float = 0.04, min_gap_s: float = 0.008) -> list[dict[str, float]]:
    """Energy-envelope note segmentation with re-attack splitting and sample-accurate onsets (Hilbert envelope).

    A note starts when the envelope rises above a hysteresis threshold, or when, inside a sounding region,
    it dips below 35 % of the running peak and re-attacks above 70 % within 40 ms (legato / rushed notes
    that touch the previous one).
    """
    x = _mono(x)
    if len(x) < sr * 0.05:
        return []
    env = np.abs(signal.hilbert(x))
    win = max(1, int(sr * 0.002))
    env = np.convolve(env, np.ones(win) / win, mode="same")
    hop = max(1, int(sr * 0.001))
    frames = env[: len(env) // hop * hop].reshape(-1, hop).max(axis=1)
    floor, top = np.percentile(frames, 10), np.percentile(frames, 99.5)
    if top - floor < 1e-6:
        return []
    on_th, off_th = floor + 0.12 * (top - floor), floor + 0.05 * (top - floor)
    regions: list[list[int]] = []
    active, start = False, 0
    for i, v in enumerate(frames):
        if not active and v >= on_th:
            active, start = True, i
        elif active and v < off_th:
            active = False
            regions.append([start, i])
    if active:
        regions.append([start, len(frames)])
    merged: list[list[int]] = []
    for s0, e0 in regions:
        if merged and (s0 - merged[-1][1]) * hop / sr < min_gap_s:
            merged[-1][1] = e0
        else:
            merged.append([s0, e0])
    # split on dips + re-attacks inside a region; each piece remembers where its search for the onset begins
    pieces: list[tuple[int, int, int]] = []  # (start_frame, end_frame, search_from_frame)
    look = int(0.04 * sr / hop)
    for s0, e0 in merged:
        cur, search, pk, i = s0, max(0, s0 - int(0.02 * sr / hop)), frames[s0], s0 + 1
        while i < e0:
            pk = max(pk, frames[i])
            if frames[i] < 0.35 * pk:
                j_end = min(e0, i + look)
                seg = frames[i:j_end]
                rise = np.nonzero(seg > 0.7 * pk)[0]
                if len(rise):
                    dip = i + int(np.argmin(seg[: rise[0] + 1]))
                    pieces.append((cur, dip, search))
                    cur, search, pk, i = dip, dip, frames[dip], dip + 1
                    continue
            i += 1
        pieces.append((cur, e0, search))
    out = []
    for s0, e0, search in pieces:
        if (e0 - s0) * hop / sr < min_note_s:
            continue
        a, b = s0 * hop, min(len(env), (s0 + 80) * hop)
        peak = float(env[a:b].max())
        lo = search * hop
        idx = np.nonzero(env[lo : b] >= 0.2 * peak)[0]
        onset = (lo + int(idx[0])) / sr if len(idx) else a / sr
        out.append({"start": onset, "end": e0 * hop / sr, "peak": peak})
    return out


def detect_onsets(x: np.ndarray, sr: int) -> np.ndarray:
    return np.array([n["start"] for n in detect_notes(x, sr)])


# --------------------------------------------------------------------------------------- YIN pitch
def yin_track(x: np.ndarray, sr: int, fmin: float = 70.0, fmax: float = 1100.0, hop_s: float = 0.005,
              threshold: float = 0.12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised YIN: returns (times, f0 Hz or nan, confidence 0..1)."""
    x = _mono(x)
    tau_min, tau_max = max(2, int(sr / fmax)), int(sr / fmin) + 1
    L = tau_max
    W = L + tau_max + 1
    hop = max(1, int(sr * hop_s))
    if len(x) < W:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    xp = np.pad(x, (0, W))
    starts = np.arange(0, len(x) - L, hop)
    nfft = 1 << int(math.ceil(math.log2(W + L)))
    rms_all = np.sqrt(np.convolve(x * x, np.ones(L) / L, mode="valid")) if len(x) >= L else np.zeros(1)
    gate = 0.03 * float(np.percentile(rms_all, 99)) if len(rms_all) else 0.0
    f0 = np.full(len(starts), np.nan)
    conf = np.zeros(len(starts))
    view = np.lib.stride_tricks.sliding_window_view(xp, W)
    for b in range(0, len(starts), 1024):
        idx = starts[b : b + 1024]
        fr = view[idx]
        r = np.fft.irfft(np.fft.rfft(fr, nfft) * np.conj(np.fft.rfft(fr[:, :L], nfft)), nfft)[:, : tau_max + 1]
        c = np.cumsum(fr * fr, axis=1)
        e0 = c[:, L - 1]
        taus = np.arange(tau_max + 1)
        e_tau = c[:, taus + L - 1] - np.where(taus > 0, c[:, np.maximum(taus - 1, 0)], 0.0)
        d = e0[:, None] + e_tau - 2.0 * r
        d[:, 0] = 0.0
        d = np.maximum(d, 0.0)
        cs = np.cumsum(d[:, 1:], axis=1)
        cmnd = np.ones_like(d)
        cmnd[:, 1:] = d[:, 1:] * taus[1:] / np.where(cs > 1e-12, cs, 1e-12)
        frame_rms = np.sqrt(e0 / L)
        for k in range(len(idx)):
            if frame_rms[k] < gate:
                continue
            row = cmnd[k]
            seg = row[tau_min : tau_max + 1]
            below = np.nonzero(seg < threshold)[0]
            if len(below):
                t = tau_min + int(below[0])
                while t + 1 <= tau_max and row[t + 1] < row[t]:
                    t += 1
            else:
                t = tau_min + int(np.argmin(seg))
                if row[t] > 0.35:
                    continue
            if 1 <= t < tau_max:
                a, bb, cc = row[t - 1], row[t], row[t + 1]
                den = a - 2 * bb + cc
                shift = 0.5 * (a - cc) / den if abs(den) > 1e-12 else 0.0
                tt = t + max(-1.0, min(1.0, shift))
            else:
                tt = float(t)
            f0[b + k] = sr / tt
            conf[b + k] = max(0.0, 1.0 - float(row[t]))
    times = (starts + L / 2) / sr
    return times, f0, conf


def note_pitches(x: np.ndarray, sr: int, notes: list[dict[str, float]], track: tuple[np.ndarray, ...] | None = None,
                 key_pcs: set[int] | None = None) -> list[dict[str, Any]]:
    times, f0, _ = track if track is not None else yin_track(x, sr)
    out = []
    for n in notes:
        lo, hi = n["start"] + 0.06, n["end"] - 0.03
        if hi - lo < 0.03:
            lo, hi = n["start"] + 0.02, n["end"]
        sel = (times >= lo) & (times <= hi) & np.isfinite(f0)
        if sel.sum() < 3:
            continue
        m = float(np.median(hz_to_midi(f0[sel])))
        if key_pcs:
            cands = [k for k in range(int(m) - 2, int(m) + 3) if k % 12 in key_pcs]
            ref = min(cands, key=lambda k: abs(k - m)) if cands else round(m)
        else:
            ref = round(m)
        frames_c = (hz_to_midi(f0[sel]) - ref) * 100.0
        out.append({"t": round(n["start"], 3), "note": midi_to_name(int(ref)), "midi": int(ref),
                    "cents": round((m - ref) * 100.0, 1), "stability_cents": round(float(np.std(frames_c)), 1)})
    return out


# --------------------------------------------------------------------------------------- timing analysis
def huber_line(t: np.ndarray, d: np.ndarray, iters: int = 40) -> tuple[float, float, np.ndarray]:
    """Robust fit d = a + b*t (Huber IRLS, k = 1.345 * MAD scale). Returns (a, b, weights)."""
    X = np.column_stack([np.ones_like(t), t])
    beta = np.linalg.lstsq(X, d, rcond=None)[0] if len(t) >= 2 else np.array([float(np.median(d)) if len(d) else 0.0, 0.0])
    w = np.ones_like(d)
    for _ in range(iters):
        r = d - X @ beta
        s = max(1.4826 * float(np.median(np.abs(r - np.median(r)))), 0.002)
        k = 1.345 * s
        w = np.where(np.abs(r) <= k, 1.0, k / np.maximum(np.abs(r), 1e-12))
        sw = np.sqrt(w)
        new = np.linalg.lstsq(X * sw[:, None], d * sw, rcond=None)[0]
        if np.allclose(new, beta, atol=1e-7):
            beta = new
            break
        beta = new
    return float(beta[0]), float(beta[1]), w


def _wrap(v: np.ndarray, step: float) -> np.ndarray:
    return (v + step / 2) % step - step / 2


def choose_grid(onsets: np.ndarray, bpm: float, start_s: float = 0.0, candidates: list[str] | None = None) -> tuple[str, float]:
    q = 60.0 / bpm
    best: tuple[float, float, str] | None = None
    scored = []
    for g in candidates or ["1/4", "1/8", "1/16", "1/8T", "1/16T"]:
        step = GRIDS[g] * q
        dev = _wrap(onsets - start_s, step)
        a = float(np.median(dev))
        err = float(np.median(np.abs(_wrap(dev - a, step)))) / (step / 2)
        scored.append((g, step, err))
    good = [s for s in scored if s[2] < 0.2]
    if good:
        g, step, err = max(good, key=lambda s: s[1])
    else:
        g, step, err = min(scored, key=lambda s: s[2])
    best = (err, step, g)
    return best[2], best[0]


def analyze_timing(onsets: np.ndarray | list[float], bpm: float, meter: str | Meter = "4/4", grid: str = "auto",
                   start_s: float = 0.0) -> dict[str, Any]:
    t = np.asarray(onsets, dtype=np.float64)
    if not (math.isfinite(bpm) and 20 <= bpm <= 400):
        return {"ok": False, "code": "INVALID_BPM", "message": "BPM must be 20..400."}
    if len(t) < 3:
        return {"ok": False, "code": "TOO_FEW_NOTES", "message": "Need at least 3 detected notes to judge timing."}
    m = parse_meter(meter)
    q = 60.0 / bpm
    if grid == "auto":
        grid, _ = choose_grid(t, bpm, start_s)
    if grid not in GRIDS:
        return {"ok": False, "code": "INVALID_GRID", "message": f"Grid must be one of {list(GRIDS)} or auto."}
    step = GRIDS[grid] * q
    a0 = float(np.median(_wrap(t - start_s, step)))
    k = np.round((t - start_s - a0) / step)
    d = t - start_s - k * step
    tc = t - float(np.mean(t))
    a, b, w = huber_line(tc, d)
    r = d - (a + b * tc)
    bar_len = m.quarters_per_bar * q
    bars = np.floor(k * step / bar_len + 1e-6).astype(int) + 1  # from the grid slot, not the noisy onset
    rushing, dragging, bar_stats = [], [], []
    for bar in sorted(set(bars.tolist())):
        sel = bars == bar
        if sel.sum() < 2:
            continue
        mean_ms = float(np.mean(r[sel])) * 1000
        bar_stats.append({"bar": bar, "mean_ms": round(mean_ms, 1), "notes": int(sel.sum())})
        if mean_ms < -RUSH_MS:
            rushing.append(bar)
        elif mean_ms > RUSH_MS:
            dragging.append(bar)
    off = np.abs(r) * 1000 > NOTE_OFF_MS
    return {
        "ok": True,
        "bpm": bpm,
        "meter": str(m),
        "grid": grid,
        "notes": int(len(t)),
        "offset_ms": round(a * 1000, 1),
        "drift_ms_per_min": round(b * 1000 * 60, 1),
        "residual_rms_ms": round(float(np.sqrt(np.mean(r * r))) * 1000, 1),
        "pct_notes_off": round(float(np.mean(off)) * 100, 1),
        "rushing_bars": rushing,
        "dragging_bars": dragging,
        "bar_stats": bar_stats[:32],
        "late_notes": [round(float(x), 3) for x in t[r * 1000 > NOTE_OFF_MS]][:16],
        "early_notes": [round(float(x), 3) for x in t[r * 1000 < -NOTE_OFF_MS]][:16],
    }


def summarize_pitch(notes: list[dict[str, Any]]) -> dict[str, Any]:
    if not notes:
        return {"ok": False, "code": "NO_PITCHED_NOTES", "message": "No stable pitched notes found."}
    c = np.array([n["cents"] for n in notes])
    return {
        "ok": True,
        "notes": len(notes),
        "mean_cents": round(float(np.mean(c)), 1),
        "mean_abs_cents": round(float(np.mean(np.abs(c))), 1),
        "pct_mild": round(float(np.mean((np.abs(c) > CENTS_MILD) & (np.abs(c) <= CENTS_OFF))) * 100, 1),
        "pct_off": round(float(np.mean(np.abs(c) > CENTS_OFF)) * 100, 1),
        "worst": sorted(notes, key=lambda n: -abs(n["cents"]))[:5],
    }


# --------------------------------------------------------------------------------------- fix planner
def plan_fix(timing: dict[str, Any], pitch: dict[str, Any] | None = None) -> dict[str, Any]:
    """Pick the least invasive fix: clip offset nudge < NewTime < NewTone/Pitcher < punch-in re-record."""
    actions: list[dict[str, Any]] = []
    t_ok = timing.get("ok", False)
    p_ok = bool(pitch and pitch.get("ok"))
    bars = 0
    if t_ok:
        bars = max(1, len(timing.get("bar_stats", [])))
    bad_bars = (len(timing.get("rushing_bars", [])) + len(timing.get("dragging_bars", []))) if t_ok else 0
    timing_bad = t_ok and (timing["pct_notes_off"] > 30.0 or bad_bars > bars / 2)
    pitch_bad = p_ok and (pitch["pct_off"] > 30.0 or pitch["mean_abs_cents"] > 40.0)
    if timing_bad or pitch_bad:
        which = [w for w, flag in (("timing", timing_bad), ("pitch", pitch_bad)) if flag]
        bars_list = sorted(set(timing.get("rushing_bars", []) + timing.get("dragging_bars", []))) if t_ok else []
        actions.append({"fix": "punch_in_rerecord", "why": f"Too many problems in {' and '.join(which)} for editing to sound natural.",
                        "bars": bars_list or "whole take",
                        "how": "Loop those bars (song position + loop), say 'record' then 'confirm', and sing the phrase again."})
        return {"primary": "punch_in_rerecord", "actions": actions}
    if t_ok and abs(timing["offset_ms"]) >= 10.0 and timing["residual_rms_ms"] <= 20.0:
        actions.append({"fix": "clip_offset_nudge", "shift_ms": round(-timing["offset_ms"], 1),
                        "why": f"Whole take is uniformly {'late' if timing['offset_ms'] > 0 else 'early'} by {abs(timing['offset_ms'])} ms (latency, not you).",
                        "how": "Nudge the audio clip earlier/later by that amount, or set the mixer track's recording latency compensation, then re-check."})
    local_timing = t_ok and bool(timing["rushing_bars"] or timing["dragging_bars"] or timing["pct_notes_off"] > 0)
    if local_timing:
        actions.append({"fix": "newtime", "rushing_bars": timing["rushing_bars"], "dragging_bars": timing["dragging_bars"],
                        "how": "Open the take in NewTime, slice at the flagged notes and drag them to the grid."})
    if p_ok and (pitch["pct_off"] > 0 or pitch["pct_mild"] > 25.0):
        actions.append({"fix": "newtone_or_pitcher", "mean_cents": pitch["mean_cents"],
                        "how": "Correct the listed notes in NewTone (center pitch), or put Pitcher on the vocal track with the song key for gentle correction."})
    if t_ok and not local_timing and abs(timing.get("drift_ms_per_min", 0)) >= 20.0:
        actions.append({"fix": "check_tempo", "why": f"Timing drifts {timing['drift_ms_per_min']} ms/min: project tempo or sample rate may not match the take."})
    if not actions:
        actions.append({"fix": "keep_take", "why": "Timing and pitch are within natural human variation."})
    return {"primary": actions[0]["fix"], "actions": actions}


# --------------------------------------------------------------------------------------- tempo & meter
METER_TEMPLATES: dict[str, list[float]] = {
    "4/4": [4, 1, 2, 1, 3, 1, 2, 1],
    "3/4": [4, 1, 2, 1, 2, 1],
    "6/8": [4, 1, 1, 2.5, 1, 1],
    "12/8": [4, 1, 1, 2, 1, 1, 3, 1, 1, 2, 1, 1],
    "5/4": [4, 1, 2, 1, 2, 1, 3, 1, 2, 1],
    "7/8": [4, 1, 2, 1, 3, 1, 1],
}


def _onset_strength(x: np.ndarray, sr: int, hop_s: float = 0.01) -> tuple[np.ndarray, float]:
    hop = max(1, int(sr * hop_s))
    n = len(x) // hop
    if n < 10:
        return np.zeros(0), hop / sr
    rms = np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1))
    rms = np.convolve(rms, np.ones(2) / 2, mode="same")
    flux = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
    return flux, hop / sr


def estimate_bpm_and_meter(audio: Any, sr: int | None = None, bpm_range: tuple[float, float] = (50.0, 220.0)) -> dict[str, Any]:
    """A-cappella tempo + meter guess. Returns the top-2 candidates; meter is inherently ambiguous."""
    x, fs = load_audio(audio, sr)
    flux, dt = _onset_strength(x, fs)
    if len(flux) < int(3.0 / dt) or float(np.max(flux)) <= 0:
        return {"ok": False, "code": "TOO_SHORT", "message": "Need at least ~3 s of rhythmic material."}
    f = flux - flux.mean()
    acf = np.correlate(f, f, mode="full")[len(f) - 1 :]
    acf /= acf[0] if acf[0] > 0 else 1.0
    lo, hi = int(0.15 / dt), min(len(acf) - 2, int(2.0 / dt))
    seg = acf[lo:hi]
    peaks, _ = signal.find_peaks(seg)
    if not len(peaks):
        return {"ok": False, "code": "NO_PULSE", "message": "No steady pulse found."}
    vmax = float(seg[peaks].max())
    cand = [p for p in peaks if seg[p] >= 0.5 * vmax and (p + lo) * dt <= 0.6]
    p = int((cand[0] if cand else peaks[int(np.argmax(seg[peaks]))]) + lo)
    a, b, c = acf[p - 1], acf[p], acf[p + 1]
    den = a - 2 * b + c
    tatum = (p + (0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0)) * dt
    # pulse strengths on the tatum grid (best phase)
    best_phase, best_sum = 0.0, -1.0
    k_max = int((len(flux) * dt) / tatum)
    for ph in np.arange(0.0, tatum, dt):
        idx = np.round((ph + np.arange(k_max) * tatum) / dt).astype(int)
        idx = idx[idx < len(flux)]
        s = float(flux[idx].sum())
        if s > best_sum:
            best_phase, best_sum = ph, s
    pulses = []
    win = max(1, int(0.03 / dt))
    for k in range(k_max):
        i = int(round((best_phase + k * tatum) / dt))
        if i >= len(flux):
            break
        pulses.append(float(flux[max(0, i - win) : i + win + 1].max()))
    s = np.array(pulses)
    scores = []
    for name, tpl in METER_TEMPLATES.items():
        G = len(tpl)
        if len(s) < 2 * G:
            continue
        nb = len(s) // G
        prof = s[: nb * G].reshape(nb, G).mean(axis=0)
        t = np.array(tpl)
        best = -1.0
        for r in range(G):
            pr = np.roll(prof, -r)
            if np.std(pr) < 1e-12:
                continue
            best = max(best, float(np.corrcoef(pr, t)[0, 1]))
        scores.append((name, best))
    if not scores:
        return {"ok": False, "code": "TOO_SHORT", "message": "Need at least two bars to guess the meter."}
    scores.sort(key=lambda z: -z[1])
    quarter_bpm = 60.0 / (2.0 * tatum)
    while quarter_bpm < bpm_range[0]:
        quarter_bpm *= 2
    while quarter_bpm > bpm_range[1]:
        quarter_bpm /= 2
    ex = np.exp(np.array([sc for _, sc in scores]) * 8)
    probs = ex / ex.sum()
    cands = []
    for (name, sc), pr in list(zip(scores, probs))[:2]:
        m = parse_meter(name)
        c = {"bpm": round(float(quarter_bpm), 1), "meter": name, "confidence": round(float(pr), 2), "fit": round(float(sc), 3)}
        if m.compound:
            c["felt_bpm"] = round(float(quarter_bpm) / 1.5, 1)
        cands.append(c)
    return {"ok": True, "candidates": cands, "tatum_ms": round(float(tatum) * 1000, 1),
            "note": "Top-2 guesses from an a-cappella pulse; 3/4 vs 6/8 and half/double tempo are inherently ambiguous."}


# --------------------------------------------------------------------------------------- melody & key
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
MAJOR_STEPS = [0, 2, 4, 5, 7, 9, 11]
MINOR_STEPS = [0, 2, 3, 5, 7, 8, 10]


def estimate_key(pcs_weights: np.ndarray) -> dict[str, Any]:
    h = np.asarray(pcs_weights, dtype=np.float64)
    if h.sum() <= 0:
        return {"ok": False, "code": "NO_NOTES"}
    best = []
    for tonic in range(12):
        for mode, prof in (("major", KK_MAJOR), ("minor", KK_MINOR)):
            best.append((float(np.corrcoef(h, np.roll(prof, tonic))[0, 1]), tonic, mode))
    best.sort(reverse=True)
    r, tonic, mode = best[0]
    steps = MAJOR_STEPS if mode == "major" else MINOR_STEPS
    scale = [NOTE_NAMES[(tonic + s) % 12] for s in steps]
    return {"ok": True, "key": f"{NOTE_NAMES[tonic]} {mode}", "tonic": NOTE_NAMES[tonic], "mode": mode, "scale": scale,
            "scale_pcs": [(tonic + s) % 12 for s in steps], "confidence": round(r - best[1][0], 3),
            "runner_up": f"{NOTE_NAMES[best[1][1]]} {best[1][2]}"}


def diatonic_chords(tonic: str, mode: str) -> list[str]:
    t = NOTE_NAMES.index(tonic)
    steps = MAJOR_STEPS if mode == "major" else MINOR_STEPS
    qual = ["", "m", "m", "", "", "m", "dim"] if mode == "major" else ["m", "dim", "", "m", "m", "", ""]
    return [NOTE_NAMES[(t + s) % 12] + q for s, q in zip(steps, qual)]


def extract_vocal_melody_and_key(audio: Any, sr: int | None = None, bpm: float | None = None, meter: str = "4/4",
                                 quantize: str = "1/16", min_note_s: float = 0.08) -> dict[str, Any]:
    """Quantized note events + key so Claude/Antigravity can write matching Piano, Strings and Vocal-Harmony parts."""
    x, fs = load_audio(audio, sr)
    if quantize not in GRIDS:
        return {"ok": False, "code": "INVALID_GRID", "message": f"quantize must be one of {list(GRIDS)}"}
    tempo_note = None
    if bpm is None:
        est = estimate_bpm_and_meter(x, fs)
        bpm = est["candidates"][0]["bpm"] if est.get("ok") else 120.0
        tempo_note = "tempo estimated from the vocal" if est.get("ok") else "tempo unknown: assumed 120 BPM"
    if not (math.isfinite(bpm) and 20 <= bpm <= 400):
        return {"ok": False, "code": "INVALID_BPM", "message": "BPM must be 20..400."}
    times, f0, _ = yin_track(x, fs)
    segs = detect_notes(x, fs)
    hop = float(times[1] - times[0]) if len(times) > 1 else 0.005
    raw_notes: list[tuple[float, float, float]] = []
    for sgm in segs:
        sel = np.nonzero((times >= sgm["start"]) & (times <= sgm["end"]) & np.isfinite(f0))[0]
        if len(sel) < 3:
            continue
        midi = signal.medfilt(hz_to_midi(f0[sel]), 5)
        rounded = np.round(midi)
        start_i = 0
        for i in range(1, len(sel) + 1):
            boundary = i == len(sel) or (rounded[i] != rounded[start_i] and np.all(rounded[i : i + 4] == rounded[i]))
            if boundary:
                t0 = sgm["start"] if start_i == 0 else float(times[sel[start_i]])
                t1 = sgm["end"] if i == len(sel) else float(times[sel[i]])
                if t1 - t0 >= min_note_s:
                    raw_notes.append((t0, t1, float(np.median(midi[start_i:i]))))
                start_i = i
    q = 60.0 / bpm
    g = GRIDS[quantize]
    notes = []
    hist = np.zeros(12)
    for t0, t1, m in raw_notes:
        mi = int(round(m))
        sb = round(t0 / q / g) * g
        eb = round(t1 / q / g) * g
        notes.append({"midi": mi, "note_name": midi_to_name(mi), "start_beat": round(sb, 4),
                      "duration_beats": round(max(g, eb - sb), 4), "cents": round((m - mi) * 100, 1)})
        hist[mi % 12] += t1 - t0
    if not notes:
        return {"ok": False, "code": "NO_PITCHED_NOTES", "message": "No stable sung notes found."}
    key = estimate_key(hist)
    chords = diatonic_chords(key["tonic"], key["mode"]) if key.get("ok") else []
    return {
        "ok": True,
        "bpm": round(float(bpm), 2),
        "meter": str(parse_meter(meter)),
        "quantize": quantize,
        "key": key.get("key"),
        "scale": key.get("scale"),
        "key_confidence": key.get("confidence"),
        "notes": notes,
        "diatonic_chords": chords,
        "harmony_hint": (f"Harmonize in {key.get('key')}: diatonic chords {', '.join(chords)}; vocal harmony a diatonic 3rd above "
                         "(or 6th below) the melody; strings sustain chord tones on the strong beats; piano on chord changes.") if chords else "",
        **({"tempo_note": tempo_note} if tempo_note else {}),
    }


# --------------------------------------------------------------------------------------- one-call coach
def coach_take(audio: Any, sr: int | None = None, bpm: float | None = None, meter: str = "4/4", grid: str = "auto",
               key: str | None = None, start_s: float = 0.0) -> dict[str, Any]:
    """Full report for a sung take: timing, pitch, and the recommended fix (compact for low-token use)."""
    try:
        x, fs = load_audio(audio, sr)
        m = parse_meter(meter)
    except Exception as exc:
        return {"ok": False, "code": "BAD_INPUT", "message": str(exc)}
    notes = detect_notes(x, fs)
    tempo_source = "given"
    if bpm is None:
        est = estimate_bpm_and_meter(x, fs)
        if not est.get("ok"):
            return {"ok": False, "code": "NEED_BPM", "message": "Could not estimate tempo; pass the project BPM."}
        bpm = est["candidates"][0]["bpm"]
        tempo_source = "estimated"
    timing = analyze_timing([n["start"] for n in notes], float(bpm), m, grid, start_s)
    key_pcs = None
    if key:
        parts = key.split()
        if parts and parts[0] in NOTE_NAMES:
            tonic = NOTE_NAMES.index(parts[0])
            steps = MINOR_STEPS if len(parts) > 1 and parts[1].lower().startswith("min") else MAJOR_STEPS
            key_pcs = {(tonic + s) % 12 for s in steps}
    pitch = summarize_pitch(note_pitches(x, fs, notes, key_pcs=key_pcs))
    return {
        "ok": True,
        "bpm": float(bpm),
        "tempo_source": tempo_source,
        "meter": str(m),
        "timing": timing,
        "pitch": pitch,
        "plan": plan_fix(timing, pitch),
    }
