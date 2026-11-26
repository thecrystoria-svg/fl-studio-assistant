"""Phase 3 — streaming meter parity with the offline analyzer, and the read-only take watcher."""

from __future__ import annotations

import hashlib
import os
import struct
from pathlib import Path

import numpy as np
import pytest

from fl_assistant.analyzer import _BS1770_SOS_48K, _compute_bs1770_lufs, _compute_true_peak_dbtp
from fl_assistant.live_audio import LOOPBACK_HELP, LoopbackCapture, StreamingMeter, kweight_sos, loopback_status
from fl_assistant.take_watcher import TakeWatcher

RNG = np.random.default_rng(7)


def tone(f, db, dur, sr, stereo=True):
    t = np.arange(int(dur * sr)) / sr
    x = (10 ** (db / 20)) * np.sin(2 * np.pi * f * t)
    return np.stack([x, x], 1) if stereo else x


def feed_random_chunks(meter, audio):
    i = 0
    while i < len(audio):
        n = int(RNG.integers(1, 4096))
        meter.process(audio[i : i + n])
        i += n
    meter.flush()


def test_kweighting_matches_bs1770_table_at_48k():
    assert np.allclose(kweight_sos(48000), _BS1770_SOS_48K, atol=1e-6)


@pytest.mark.parametrize("sr", [44100, 48000, 96000])
def test_streaming_integrated_matches_offline_and_reference(sr):
    audio = tone(997, -23, 12, sr)
    m = StreamingMeter(sr, 2)
    feed_random_chunks(m, audio)
    snap = m.snapshot()
    offline, _ = _compute_bs1770_lufs(audio.astype(np.float32), sr)
    assert abs(snap["integrated_lufs"] - (-23.0)) <= 0.1
    assert abs(snap["integrated_lufs"] - offline) <= 0.1
    assert abs(snap["momentary_lufs"] + 23.0) <= 0.15 and abs(snap["short_term_lufs"] + 23.0) <= 0.15


def test_streaming_gating_ignores_silence_and_quiet_tail():
    sr = 48000
    audio = np.concatenate([tone(997, -23, 10, sr), np.zeros((sr * 10, 2)), tone(997, -45, 10, sr)])
    m = StreamingMeter(sr, 2)
    feed_random_chunks(m, audio)
    assert abs(m.snapshot()["integrated_lufs"] + 23.0) <= 0.15


def test_true_peak_across_random_block_edges_matches_offline():
    sr = 48000
    n = np.arange(sr * 2)
    x = 0.99 * np.sin(2 * np.pi * (sr / 4) * n / sr + np.pi / 4)
    audio = np.stack([x, x], 1)
    m = StreamingMeter(sr, 2)
    feed_random_chunks(m, audio)
    off = _compute_true_peak_dbtp(audio.astype(np.float32))
    snap = m.snapshot()
    assert snap["sample_peak_dbfs"] < -2.9
    assert abs(snap["true_peak_dbtp"] - off) <= 0.2 and snap["true_peak_dbtp"] > -0.6


def test_correlation_and_non_finite_input():
    sr = 48000
    nz = RNG.normal(0, 0.1, sr * 4)
    m = StreamingMeter(sr, 2)
    m.process(np.stack([nz, -nz], 1))
    assert m.snapshot()["correlation"] < -0.99
    m2 = StreamingMeter(sr, 2)
    bad = np.stack([nz, nz], 1)
    bad[100, 0] = np.nan
    bad[200, 1] = np.inf
    m2.process(bad)
    snap = m2.snapshot()
    assert snap["correlation"] > 0.99 and np.isfinite(snap["true_peak_dbtp"])


def test_meter_validates_inputs():
    with pytest.raises(ValueError):
        StreamingMeter(1, 2)
    m = StreamingMeter(48000, 2)
    with pytest.raises(ValueError):
        m.process(np.zeros((10, 3)))
    assert m.snapshot()["integrated_lufs"] == -120.0


def test_loopback_degrades_gracefully_without_pyaudiowpatch(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def no_pyaudio(name, *a, **k):
        if name.startswith("pyaudiowpatch"):
            raise ImportError("not installed")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", no_pyaudio)
    st = loopback_status()
    assert st["ok"] is False and st["code"] == "LOOPBACK_UNAVAILABLE" and "pyaudiowpatch" in st["message"]
    r = LoopbackCapture().start()
    assert r["code"] == "LOOPBACK_UNAVAILABLE" and r["message"] == LOOPBACK_HELP


# ------------------------------------------------------------------------------------- take watcher
def _wav_bytes(x: np.ndarray, sr: int = 44100) -> bytes:
    data = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    fmt = struct.pack("<HHIIHH", 1, 1, sr, sr * 2, 2, 16)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _snapshot(folder: Path) -> dict[str, tuple[int, str]]:
    return {p.name: (p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(folder.iterdir())}


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_watcher_settles_analyzes_and_never_writes_into_recorded(tmp_path):
    rec = tmp_path / "MyFLData" / "Audio" / "Recorded"
    rec.mkdir(parents=True)
    other = rec / "older take.wav"
    other.write_bytes(_wav_bytes(0.1 * np.sin(np.arange(44100) / 10)))
    payload = _wav_bytes(0.3 * np.sin(2 * np.pi * 220 * np.arange(44100 * 2) / 44100))
    take = rec / "Vocal_take_01.wav"
    fh = open(take, "wb")  # the "FL recorder" handle is opened BEFORE the folder becomes protected

    clock = Clock()
    seen = []
    w = TakeWatcher(rec, on_take=seen.append, clock=clock)
    # this process can no longer write inside the watched folder
    with pytest.raises(PermissionError):
        open(rec / "sneaky.json", "w")  # noqa: SIM115
    with pytest.raises(PermissionError):
        os.remove(other)

    fh.write(payload[:1000])
    fh.flush()
    w.notify(take)
    assert w.poll_once() == []  # first sight
    clock.t += 1.0
    fh.write(payload[1000:])
    fh.flush()
    assert w.poll_once() == []  # still growing -> settle timer restarts
    fh.close()
    clock.t += 1.0
    before = _snapshot(rec)
    assert w.poll_once() == []  # stable for only 1.0 s (< 1.5 s settle)
    clock.t += 0.4
    assert w.poll_once() == []  # 1.4 s
    clock.t += 0.2
    done = w.poll_once()  # 1.6 s -> analysed
    after = _snapshot(rec)

    assert len(done) == 1 and done[0]["take"] == "Vocal_take_01.wav" and done[0]["ok"] is True
    assert done[0]["summary"]["duration_sec"] == 2.0 and seen == done
    assert before == after  # zero writes inside the watched folder
    assert sorted(p.name for p in rec.iterdir()) == ["Vocal_take_01.wav", "older take.wav"]
    cache = list((tmp_path / "_fla_data" / "takes").glob("*.json"))
    assert len(cache) == 1
    assert w.poll_once() == []  # processed once


def test_watcher_ignores_non_wav_outside_paths_and_retries_locked_files(tmp_path, monkeypatch):
    rec = tmp_path / "Rec"
    rec.mkdir()
    (rec / "a.wav").write_bytes(_wav_bytes(0.2 * np.ones(44100)))
    (rec / "notes.txt").write_text("x")
    clock = Clock()
    w = TakeWatcher(rec, clock=clock, analyze_fn=lambda p: {"ok": True, "metrics": {"duration_sec": 1, "peak_dbfs": 0,
                    "true_peak_dbtp": 0, "integrated_lufs": -10, "clipped_samples": 0}, "coaching": []})
    w.notify(rec / "notes.txt")
    w.notify(tmp_path / "elsewhere.wav")
    assert w.scan_existing() == 1
    locked = {"on": True}
    monkeypatch.setattr(w, "_readable", lambda p: not locked["on"])
    w.poll_once()
    clock.t += 2
    assert w.poll_once() == []  # locked by FL: wait
    locked["on"] = False
    clock.t += 0.1
    assert len(w.poll_once()) == 1


def test_watcher_requires_existing_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        TakeWatcher(tmp_path / "missing")


def test_watchdog_live_mode_starts_and_stops(tmp_path):
    pytest.importorskip("watchdog")
    rec = tmp_path / "Live"
    rec.mkdir()
    w = TakeWatcher(rec, settle_sec=0.2)
    assert w.start(poll_interval=0.05)["ok"] is True
    w.stop()
