"""Phases 1-6 REST surface (needs fastapi + httpx; skipped elsewhere). The bridge is a Pitcherd wired to the
real controller script on fake FL modules, so no real MIDI is ever touched."""

from __future__ import annotations

import io
import struct

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from _fakefl import wired  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import fl_assistant.server as server  # noqa: E402


def _wav(x: np.ndarray, sr: int = 44100) -> bytes:
    data = (np.clip(x, -1, 1) * 32767).astype("<i2").tobytes()
    fmt = struct.pack("<HHIIHH", 1, 1, sr, sr * 2, 2, 16)
    body = b"WAVE" + b"fmt " + struct.pack("<I", 16) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _sung_eighths(n=24, sr=44100, offset=0.0):
    out = np.zeros(int((1.5 + n * 0.25) * sr))
    for k in range(n):
        f = 440 * 2 ** ((60 + k % 5 - 69) / 12)
        t = np.arange(int(0.2 * sr)) / sr
        env = np.minimum(1, t / 0.005) * np.clip((0.2 - t) / 0.02, 0, 1)
        i = int((1.0 + k * 0.25 + offset) * sr)
        out[i : i + len(t)] += 0.5 * env * np.sin(2 * np.pi * f * t)
    return out


@pytest.fixture()
def rig(monkeypatch):
    d, fl, link = wired(monkeypatch)
    d.ping()
    monkeypatch.setattr(server, "bridge", d)
    monkeypatch.setattr(server.realtime, "bridge", d)
    monkeypatch.setattr(server.realtime, "_pending", None)
    return TestClient(server.app), d, fl, link


def test_state_endpoint(rig):
    c, d, fl, link = rig
    r = c.get("/api/state")
    assert r.status_code == 200 and r.json()["state"]["tempo"] == 128.0 and r.json()["state"]["protocol"] == "sysex_v2"


def test_replay_and_save_confirmation_over_rest(rig):
    c, d, fl, link = rig
    assert c.post("/api/fl/replay").json()["intent"] == "replay" and fl.playing is True
    assert c.post("/api/fl/transport", json={"action": "save"}).status_code == 409
    assert c.post("/api/fl/transport", json={"action": "save", "confirm": True}).status_code == 200


def test_drums_and_notes(rig):
    c, d, fl, link = rig
    r = c.post("/api/fl/drums", json={"channel": 1, "pattern": "x...x...x...x..."})
    assert r.status_code == 200 and fl.grid[(1, 4)] == 1
    assert c.post("/api/fl/drums", json={"channel": 1, "pattern": "x?x"}).status_code == 400
    r = c.post("/api/fl/notes", json={"chords": "C", "beats_per_chord": 0.25, "bpm": 240})
    assert r.status_code == 200 and r.json()["messages"] == 6


def test_plugin_discover_and_semantic(rig):
    c, d, fl, link = rig
    names = [f"Band {b} {k}" for b in range(1, 8) for k in ("level", "freq", "width")]

    def fmt(p, v):
        k = names[p].split()[-1]
        return f"{20 * 1000 ** v:.0f} Hz" if k == "freq" else f"{-18 + 36 * v:.1f} dB"

    fl.add_plugin(2, 0, "Fruity parametric EQ 2", names, fmt)
    assert c.get("/api/fl/plugins/maps").json()["ok"] is True
    r = c.post("/api/fl/plugins/discover", json={"index": 2, "slot": 0})
    assert r.status_code == 200 and r.json()["known_as"] == "Fruity Parametric EQ 2"
    r = c.post("/api/fl/plugins/semantic", json={"index": 2, "slot": 0, "plugin": "Fruity Parametric EQ 2", "param": "band2_gain", "value": -3})
    assert r.status_code == 200 and r.json()["display"] == "-3.0 dB"
    assert c.post("/api/fl/plugins/semantic", json={"index": 2, "slot": 0, "plugin": "Maximus", "param": "master_ceiling", "value": -1}).status_code == 400


def test_export_mid(rig, tmp_path):
    c, *_ = rig
    r = c.post("/api/export/mid", json={"filename": "idea", "bpm": 90, "meter": "6/8",
                                        "tracks": [{"name": "Chords", "chords": "Am F C G"}, {"name": "Drums", "channel": 10, "drums": {"kick": "x.....x....."}}]})
    assert r.status_code == 200 and r.json()["path"].endswith("idea.mid")
    assert c.post("/api/export/mid", json={"filename": "x", "tracks": [{"chords": "Cxyz"}]}).status_code == 400


def test_coach_melody_tempo_uploads(rig):
    c, *_ = rig
    wav = _wav(_sung_eighths(offset=0.035))
    r = c.post("/api/coach", files={"file": ("take.wav", wav, "audio/wav")}, data={"bpm": "120", "meter": "4/4"})
    assert r.status_code == 200, r.text
    assert abs(r.json()["timing"]["offset_ms"] - 35) < 4
    r = c.post("/api/melody", files={"file": ("take.wav", wav, "audio/wav")}, data={"bpm": "120"})
    assert r.status_code == 200 and r.json()["notes"]
    r = c.post("/api/tempo", files={"file": ("take.wav", wav, "audio/wav")})
    assert r.status_code in (200, 400)
    assert c.post("/api/coach", files={"file": ("t.wav", wav, "audio/wav")}, data={"bpm": "1000"}).status_code == 400
    assert c.post("/api/coach", files={"file": ("t.wav", wav, "audio/wav")}, headers={"Origin": "https://evil.example"}).status_code == 403


def test_misc_endpoints(rig):
    c, *_ = rig
    assert "available" in c.get("/api/live/loopback").json()
    assert c.get("/api/takes").json()["watching"] is False
    pkt = c.post("/api/escalation", json={"text": "write strings for my chorus"}).json()["packet"]
    assert pkt["tokens_est"] <= 300 and pkt["fl"]["tempo"] == 128.0
    assert c.post("/api/takes/watch", json={"folder": "Z:/definitely/missing"}).status_code == 404
