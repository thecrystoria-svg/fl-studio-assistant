"""Phase 0 — FastAPI hardening: Host/Origin guard, upload byte limit, WebSocket token/Origin/malformed frames.

Needs fastapi + httpx (present in the Windows Python used by the MCP server). Skipped elsewhere.
No test here can reach real MIDI: the module-level bridge is swapped for a recording fake.
"""

from __future__ import annotations

import struct

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi import FastAPI, File, UploadFile  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from starlette.websockets import WebSocketDisconnect  # noqa: E402

import fl_assistant.server as server  # noqa: E402
from fl_assistant.bridge import FLBridge  # noqa: E402


def _float_wav(seconds: float = 1.0, sr: int = 44100) -> bytes:
    x = (0.2 * np.sin(2 * np.pi * 440 * np.arange(int(sr * seconds)) / sr)).astype("<f4")
    data = np.stack([x, x], 1).tobytes()
    fmt = struct.pack("<HHIIHH", 3, 2, sr, sr * 8, 8, 32)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


@pytest.fixture()
def client(monkeypatch):
    sent: list[int] = []
    fake = FLBridge(
        sender=lambda port, dword: sent.append(dword) or {"ok": True},
        port_lister=lambda: {"inputs": [], "outputs": [{"id": 1, "name": "FLAssistant", "direction": "out"}]},
    )
    monkeypatch.setattr(server, "bridge", fake)
    monkeypatch.setattr(server.realtime, "bridge", fake)
    monkeypatch.setattr(server.realtime, "_pending", None)
    c = TestClient(server.app)
    c.sent = sent  # type: ignore[attr-defined]
    return c


def _ws_url(token: str | None = None) -> str:
    return f"/ws/realtime?token={server.SESSION_TOKEN if token is None else token}"


# ---------------------------------------------------------------- Host / Origin guard
def test_foreign_host_header_is_rejected(client):
    r = client.get("/api/brief", headers={"host": "evil.example:8765"})
    assert r.status_code == 403 and r.json()["code"] == "FOREIGN_HOST"


@pytest.mark.parametrize("host", ["127.0.0.1:8765", "localhost:8765", "[::1]:8765", "testserver"])
def test_local_hosts_are_allowed(client, host):
    assert client.get("/api/safety-policy", headers={"host": host}).status_code == 200


def test_cross_site_state_change_is_rejected(client):
    r = client.post("/api/fl/transport", json={"action": "stop"}, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403 and r.json()["code"] == "FOREIGN_ORIGIN"
    r = client.post("/api/analyze", files={"file": ("x.wav", _float_wav(0.2), "audio/wav")}, headers={"Origin": "null"})
    assert r.status_code == 403
    assert client.sent == []


def test_same_origin_and_non_browser_requests_work(client):
    assert client.post("/api/fl/transport", json={"action": "stop"}, headers={"Origin": "http://127.0.0.1:8765"}).status_code == 200
    assert client.post("/api/fl/transport", json={"action": "stop"}).status_code == 200


# ---------------------------------------------------------------- transport policy over REST
def test_save_requires_confirm_flag(client):
    r = client.post("/api/fl/transport", json={"action": "save"})
    assert r.status_code == 409 and r.json()["code"] == "CONFIRMATION_REQUIRED" and client.sent == []
    assert client.post("/api/fl/transport", json={"action": "save", "confirm": True}).status_code == 200
    assert len(client.sent) == 1


def test_record_and_undo_require_confirm_flag(client):
    r = client.post("/api/fl/transport", json={"action": "record", "enabled": True})
    assert r.status_code == 409 and r.json()["code"] == "CONFIRMATION_REQUIRED"
    r = client.post("/api/fl/transport", json={"action": "undo"})
    assert r.status_code == 409
    assert client.sent == []
    assert client.post("/api/fl/transport", json={"action": "undo", "confirm": True}).status_code == 200
    assert len(client.sent) == 1


def test_play_disabled_is_400(client):
    assert client.post("/api/fl/transport", json={"action": "play", "enabled": False}).status_code == 400
    assert client.sent == []


def test_non_finite_query_params_are_422(client):
    for q in ("/api/acoustics/wave?freq_hz=inf", "/api/acoustics/mic?distance_cm=nan", "/api/acoustics/bpm?bpm=nan"):
        assert client.get(q).status_code == 422, q


def test_client_errors_are_4xx_not_500(client):
    assert client.get("/api/acoustics/comb").status_code == 400
    r = client.post("/api/analyze", files={"file": ("x.wav", b"not a wav", "audio/wav")})
    assert r.status_code == 400 and r.json()["code"] == "WAV_READ_ERROR"


# ---------------------------------------------------------------- uploads
def test_float_wav_upload_reports_original_filename(client):
    r = client.post("/api/analyze", files={"file": ("my mix.wav", _float_wav(), "audio/wav")}, data={"mode": "mix"})
    assert r.status_code == 200, r.text
    assert r.json()["metrics"]["file"] == "my mix.wav"


def _limited_app(limit: int) -> TestClient:
    app = FastAPI()
    app.add_middleware(server.LocalOnlyGuard, max_upload_bytes=limit)

    @app.post("/api/analyze")
    async def analyze(file: UploadFile = File(...)) -> dict:
        return {"size": len(await file.read())}

    return TestClient(app)


def test_upload_over_limit_rejected_by_content_length():
    c = _limited_app(10_000)
    assert c.post("/api/analyze", files={"file": ("a.wav", b"\x00" * 5_000, "audio/wav")}).status_code == 200
    r = c.post("/api/analyze", files={"file": ("a.wav", b"\x00" * 50_000, "audio/wav")})
    assert r.status_code == 413


def test_upload_over_limit_rejected_when_streamed_without_length():
    c = _limited_app(10_000)
    boundary = "fla"
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\n"
            "Content-Type: audio/wav\r\n\r\n").encode()
    tail = f"\r\n--{boundary}--\r\n".encode()

    def gen():
        yield head
        for _ in range(20):
            yield b"\x00" * 4096
        yield tail

    r = c.post("/api/analyze", content=gen(), headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    assert r.status_code == 413


def test_handler_enforces_limit_too(client, monkeypatch):
    monkeypatch.setattr(server, "MAX_UPLOAD_BYTES", 1000)
    r = client.post("/api/analyze", files={"file": ("a.wav", _float_wav(0.2), "audio/wav")})
    assert r.status_code == 413 and r.json()["code"] == "UPLOAD_TOO_LARGE"


# ---------------------------------------------------------------- dashboard + WebSocket
def test_index_injects_session_token(client):
    r = client.get("/")
    assert r.status_code == 200
    assert server.SESSION_TOKEN in r.text and "__FLA_SESSION_TOKEN__" not in r.text
    assert r.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("token", ["", "wrong-token"])
def test_ws_requires_token(client, token):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(_ws_url(token)) as ws:
            ws.receive_json()


def test_ws_rejects_foreign_origin_even_with_token(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(_ws_url(), headers={"origin": "https://evil.example"}) as ws:
            ws.receive_json()


def test_ws_survives_malformed_frames(client):
    with client.websocket_connect(_ws_url(), headers={"origin": "http://localhost:8765"}) as ws:
        assert ws.receive_json()["type"] == "welcome"
        ws.send_text("{bad")
        assert ws.receive_json()["code"] == "BAD_JSON"
        ws.send_json([1, 2])
        assert ws.receive_json()["code"] == "BAD_MESSAGE"
        ws.send_json({"text": 123})
        assert ws.receive_json()["code"] == "BAD_MESSAGE"
        ws.send_bytes(b"\x00\x01")
        assert ws.receive_json()["code"] == "BINARY_NOT_SUPPORTED"
        ws.send_json({"text": "x" * 600})
        assert ws.receive_json()["code"] == "TEXT_TOO_LONG"
        ws.send_text("x" * 5000)
        assert ws.receive_json()["code"] == "TEXT_TOO_LONG"
        ws.send_json({"text": "bpm 128"})
        reply = ws.receive_json()
        assert reply["type"] == "reply" and reply["ok"] is True
    assert client.sent == []


def test_ws_record_needs_spoken_confirmation(client):
    with client.websocket_connect(_ws_url()) as ws:
        ws.receive_json()
        ws.send_json({"text": "record track 2"})
        staged = ws.receive_json()
        assert staged["awaiting_confirmation"] is True and client.sent == []
        ws.send_json({"text": "confirm"})
        done = ws.receive_json()
        assert done["ok"] is True and len(client.sent) == 4
