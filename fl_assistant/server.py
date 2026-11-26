"""FastAPI Studio Control Center, Realtime WebSocket Assistant, Distribution Checker & OpenAPI Server."""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from .acoustics import (
    bpm_timing_grid,
    comb_filter_and_phase,
    digital_audio_math,
    mic_placement_physics,
    room_modes,
    wave_and_boundary_math,
)
from .analyzer import analyze_wav, check_distribution_readiness
from .coach import coach_take, estimate_bpm_and_meter, extract_vocal_melody_and_key
from .escalation import build_escalation_packet
from .live_audio import loopback_status
from .midi_builder import NoteStreamer, drum_pattern_events, melody, parse_step_pattern, progression, write_midi
from .pitcherd import DaemonProxy
from .plugin_maps import SemanticPluginController, map_summary
from .connectors import get_connector_configs, install_ai_clients
from .doctor import run_doctor, studio_brief
from .installer import install_fl_script
from .knowledge import get_topic, list_topics, search_knowledge
from .realtime import RealtimeStudioAssistant
from .safety import get_safety_policy, safe_open_write, safe_temp_path
from .win_audio_midi import test_microphone_signal

STATIC_DIR = Path(__file__).resolve().parent / "static"

# ---------------------------------------------------------------------------------------------
# Local-only hardening (Phase 0)
# ---------------------------------------------------------------------------------------------
MAX_UPLOAD_BYTES = int(float(os.environ.get("FLA_MAX_UPLOAD_MB", "256")) * 1024 * 1024)
UPLOAD_PATHS = {"/api/analyze", "/api/distribute", "/api/coach", "/api/melody", "/api/tempo"}
MAX_WS_FRAME_CHARS = 4000
MAX_UTTERANCE_CHARS = 500
SESSION_TOKEN = os.environ.get("FLA_TOKEN") or secrets.token_urlsafe(24)
_LOCAL_HOSTNAMES = {"127.0.0.1", "localhost", "::1", "testserver"} | {
    h.strip().lower() for h in os.environ.get("FLA_ALLOWED_HOSTS", "").split(",") if h.strip()
}


def _hostname(value: str) -> str:
    value = value.strip().lower()
    if value.startswith("["):
        return value[1 : value.find("]")] if "]" in value else value
    return value.split(":", 1)[0]


def is_local_host_header(host: str | None) -> bool:
    return bool(host) and _hostname(host) in _LOCAL_HOSTNAMES


def is_allowed_origin(origin: str | None) -> bool:
    """Browser Origin allowlist: only pages served from this machine (any port)."""
    if not origin or origin == "null":
        return False
    parsed = urlparse(origin)
    return parsed.scheme in {"http", "https"} and (parsed.hostname or "") in _LOCAL_HOSTNAMES


class _BodyTooLarge(HTTPException):
    """Raised mid-stream; an HTTPException so FastAPI's body parser re-raises it as a 413 instead of a 400."""

    def __init__(self) -> None:
        super().__init__(status_code=413, detail=f"Upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")


class LocalOnlyGuard:
    """ASGI guard: rejects foreign Host headers (DNS rebinding), cross-site state-changing requests,
    and oversized uploads before they are buffered."""

    def __init__(self, app: Any, max_upload_bytes: int = MAX_UPLOAD_BYTES) -> None:
        self.app = app
        self.max_upload_bytes = max_upload_bytes

    @staticmethod
    async def _reject(send: Any, status: int, code: str, message: str) -> None:
        body = json.dumps({"ok": False, "code": code, "message": message}).encode()
        await send({"type": "http.response.start", "status": status, "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] not in {"http", "websocket"}:
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        if not is_local_host_header(headers.get("host")):
            if scope["type"] == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            else:
                await self._reject(send, 403, "FOREIGN_HOST", "This local studio server only answers to localhost.")
            return
        if scope["type"] == "websocket":
            await self.app(scope, receive, send)
            return

        method = scope.get("method", "GET").upper()
        origin = headers.get("origin")
        if method not in {"GET", "HEAD", "OPTIONS"} and origin is not None and not is_allowed_origin(origin):
            await self._reject(send, 403, "FOREIGN_ORIGIN", "Cross-site requests are not allowed.")
            return

        if method == "POST" and scope.get("path") in UPLOAD_PATHS:
            length = headers.get("content-length")
            if length is not None and length.isdigit() and int(length) > self.max_upload_bytes:
                await self._reject(send, 413, "UPLOAD_TOO_LARGE", f"Upload exceeds {self.max_upload_bytes // (1024 * 1024)} MB limit.")
                return
            seen = 0
            started = False

            async def limited_receive() -> Any:
                nonlocal seen
                msg = await receive()
                if msg.get("type") == "http.request":
                    seen += len(msg.get("body", b""))
                    if seen > self.max_upload_bytes:
                        raise _BodyTooLarge()
                return msg

            async def tracking_send(msg: Any) -> None:
                nonlocal started
                if msg.get("type") == "http.response.start":
                    started = True
                await send(msg)

            try:
                await self.app(scope, limited_receive, tracking_send)
            except _BodyTooLarge:
                if not started:
                    await self._reject(send, 413, "UPLOAD_TOO_LARGE", f"Upload exceeds {self.max_upload_bytes // (1024 * 1024)} MB limit.")
            return
        await self.app(scope, receive, send)


app = FastAPI(
    title="FL Studio AI Assistant",
    version="0.2.0",
    description=(
        "Universal bridge for Claude, Antigravity, OpenAPI & CLI agents: FL Studio MIDI control, "
        "Windows audio/ASIO diagnostics, zero-token realtime voice/text router, ITU-R BS.1770 mix & "
        "cross-platform distribution analyzer, sound/air physics, DJ, instruments, and plugin skills."
    ),
)
app.add_middleware(LocalOnlyGuard)
# Thin client of pitcherd (the single owner of the MIDI ports). Lazy: importing never opens MIDI or binds ports.
bridge = DaemonProxy()
realtime = RealtimeStudioAssistant(bridge)
_take_watcher: Any = None


class MicTestRequest(BaseModel):
    device_id: int = Field(default=0, ge=0)
    duration_sec: float = Field(default=1.2, ge=0.3, le=5.0)


class TransportRequest(BaseModel):
    action: Literal[
        "query_state",
        "ping",
        "play",
        "stop",
        "record",
        "loop_mode",
        "metronome",
        "count_in",
        "overdub",
        "loop_record",
        "undo",
        "save",
        "song_pos",
        "pattern_jump",
    ]
    enabled: bool = True
    value: float | None = Field(default=None, allow_inf_nan=False)
    confirm: bool = False


class MixerRequest(BaseModel):
    track: int = Field(ge=0, le=125)
    action: Literal["select", "arm", "mute", "solo", "volume", "pan", "route_to"]
    value: float | bool = True
    dest_track: int | None = Field(default=None, ge=0, le=125)


class ChannelRequest(BaseModel):
    channel: int = Field(ge=0, le=125)
    action: Literal["select", "mute", "solo", "volume", "pan"]
    value: float | bool = True


class PluginParamRequest(BaseModel):
    track_or_channel: int = Field(ge=0, le=125)
    slot: int = Field(ge=0, le=127)
    param_idx: int = Field(ge=0, le=127)
    value: float = Field(ge=0.0, le=1.0)
    target: Literal["mixer", "channel"] = "mixer"


class RoomModesRequest(BaseModel):
    length_m: float = Field(gt=0.5)
    width_m: float = Field(gt=0.5)
    height_m: float = Field(gt=0.5)
    temp_c: float = Field(default=20.0, ge=-20.0, le=50.0)


class UtteranceRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)


class ConnectClientsRequest(BaseModel):
    apply: bool = False
    targets: list[str] | None = None


def _status_for(result: dict) -> int:
    if result.get("ok"):
        return 200
    code = result.get("code", "")
    if code == "FL_FILES_RESTRICTED":
        return 403
    if code in {"NO_VIRTUAL_MIDI", "FL_NOT_FOUND", "NO_INPUT_DEVICE", "NO_ACK", "PITCHERD_UNREACHABLE", "API_UNAVAILABLE", "NO_PLUGIN", "NOT_SUPPORTED"}:
        return 503
    if code == "CONFIRMATION_REQUIRED":
        return 409
    if code == "UPLOAD_TOO_LARGE":
        return 413
    if code == "FILE_NOT_FOUND":
        return 404
    if code in {
        "INVALID_ACTION",
        "INVALID_TRACK",
        "INVALID_CHANNEL",
        "INVALID_INDEX",
        "INVALID_SLOT",
        "INVALID_PARAM",
        "INVALID_PATTERN",
        "INVALID_PLATFORM",
        "UNSUPPORTED_FORMAT",
        "TOPIC_NOT_FOUND",
        "EMPTY_QUERY",
        "EMPTY_INPUT",
        "INVALID_FREQ",
        "INVALID_DIMENSIONS",
        "INVALID_BPM",
        "INVALID_VALUE",
        "INVALID_PARAMS",
        "INVALID_DEVICE_ID",
        "INVALID_DISTANCE",
        "INVALID_DELAY",
        "MISSING_INPUT",
        "WAV_READ_ERROR",
        "INVALID_GRID",
        "INVALID_FILENAME",
        "WRONG_PLUGIN",
        "UNKNOWN_PLUGIN",
        "UNKNOWN_PARAM",
        "PARAM_NOT_FOUND",
        "BAD_INPUT",
        "NEED_BPM",
        "TOO_FEW_NOTES",
        "NO_PITCHED_NOTES",
        "TOO_SHORT",
        "NO_PULSE",
        "RESERVED_CHANNEL",
    }:
        return 400
    return 500


@app.get("/")
def index() -> HTMLResponse:
    """Serve the dashboard with the per-process WebSocket session token injected (same-origin only)."""
    with open(STATIC_DIR / "index.html", "r", encoding="utf-8") as fh:
        html = fh.read()
    html = html.replace("__FLA_SESSION_TOKEN__", SESSION_TOKEN)
    return HTMLResponse(html, headers={"Cache-Control": "no-store", "X-Frame-Options": "DENY"})


@app.get("/api/doctor")
def api_doctor() -> dict:
    return run_doctor()


@app.get("/api/brief")
def api_brief() -> dict:
    return studio_brief()


@app.get("/api/connectors")
def api_connectors() -> dict:
    return get_connector_configs()


@app.get("/api/safety-policy")
def api_safety_policy() -> dict:
    return get_safety_policy()


@app.post("/api/connectors/install")
def api_connectors_install(payload: ConnectClientsRequest) -> JSONResponse:
    res = install_ai_clients(apply=payload.apply, targets=payload.targets)
    return JSONResponse(status_code=200 if res["ok"] else 400, content=res)


@app.post("/api/mic-test")
def api_mic_test(payload: MicTestRequest) -> JSONResponse:
    result = test_microphone_signal(device_id=payload.device_id, duration_sec=payload.duration_sec)
    return JSONResponse(status_code=_status_for(result), content=result)


@app.post("/api/install-script")
def api_install_script() -> JSONResponse:
    result = install_fl_script()
    return JSONResponse(status_code=_status_for(result), content=result)


@app.post("/api/realtime/command")
def api_realtime_command(payload: UtteranceRequest) -> JSONResponse:
    result = realtime.handle_utterance(payload.text)
    if result.get("ok"):
        return JSONResponse(status_code=200, content=result)
    # Return structured error with proper status when hardware/MIDI missing vs bad request
    code = (result.get("data") or {}).get("code", result.get("code", ""))
    status = 503 if code in {"NO_VIRTUAL_MIDI", "FL_NOT_FOUND", "NO_INPUT_DEVICE"} else 400
    return JSONResponse(status_code=status, content=result)


def _ws_error(code: str, message: str) -> dict[str, Any]:
    return {"type": "error", "ok": False, "code": code, "message": message}


@app.websocket("/ws/realtime")
async def ws_realtime(websocket: WebSocket) -> None:
    """Full-duplex realtime socket for zero-token voice/text commands & proactive studio suggestions.

    Requires the per-process session token (``?token=``) and, for browsers, a local Origin.
    Malformed frames get a structured error instead of killing the socket.
    """
    origin = websocket.headers.get("origin")
    token = websocket.query_params.get("token", "")
    if (origin is not None and not is_allowed_origin(origin)) or not secrets.compare_digest(token, SESSION_TOKEN):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    try:
        await websocket.send_json(
            {
                "type": "welcome",
                "brief": await run_in_threadpool(studio_brief),
                "suggestion": await run_in_threadpool(realtime.proactive_suggestion),
            }
        )
        while True:
            msg = await websocket.receive()
            if msg.get("type") == "websocket.disconnect":
                return
            raw = msg.get("text")
            if raw is None:
                await websocket.send_json(_ws_error("BINARY_NOT_SUPPORTED", "Send JSON text frames like {\"text\": \"stop\"}."))
                continue
            if len(raw) > MAX_WS_FRAME_CHARS:
                await websocket.send_json(_ws_error("TEXT_TOO_LONG", f"Frame exceeds {MAX_WS_FRAME_CHARS} characters."))
                continue
            try:
                payload = json.loads(raw)
            except (ValueError, RecursionError):
                await websocket.send_json(_ws_error("BAD_JSON", "Frame is not valid JSON."))
                continue
            text = payload.get("text") if isinstance(payload, dict) else None
            if not isinstance(text, str):
                await websocket.send_json(_ws_error("BAD_MESSAGE", "Expected an object with a string 'text' field."))
                continue
            text = text.strip()
            if len(text) > MAX_UTTERANCE_CHARS:
                await websocket.send_json(_ws_error("TEXT_TOO_LONG", f"Commands are limited to {MAX_UTTERANCE_CHARS} characters."))
                continue
            if text == "__brief__":
                await websocket.send_json({"type": "brief", "brief": await run_in_threadpool(studio_brief)})
            else:
                reply = await run_in_threadpool(realtime.handle_utterance, text)
                await websocket.send_json({"type": "reply", **reply})
    except WebSocketDisconnect:
        return


@app.post("/api/fl/transport")
def api_transport(payload: TransportRequest) -> JSONResponse:
    result = bridge.transport_action(payload.action, enabled=payload.enabled, value=payload.value, confirmed=payload.confirm)
    return JSONResponse(status_code=_status_for(result), content=result)


@app.post("/api/fl/mixer")
def api_mixer(payload: MixerRequest) -> JSONResponse:
    result = bridge.mixer_action(payload.track, payload.action, payload.value, dest_track=payload.dest_track)
    return JSONResponse(status_code=_status_for(result), content=result)


@app.post("/api/fl/channel")
def api_channel(payload: ChannelRequest) -> JSONResponse:
    result = bridge.channel_action(payload.channel, payload.action, payload.value)
    return JSONResponse(status_code=_status_for(result), content=result)


@app.post("/api/fl/plugin")
def api_plugin(payload: PluginParamRequest) -> JSONResponse:
    result = bridge.set_plugin_param(
        payload.track_or_channel,
        payload.slot,
        payload.param_idx,
        payload.value,
        target=payload.target,
    )
    return JSONResponse(status_code=_status_for(result), content=result)


async def _handle_wav_upload(file: UploadFile, callback) -> JSONResponse:
    filename = Path(file.filename or "upload.wav").name
    if not filename.lower().endswith(".wav"):
        return JSONResponse(
            status_code=400,
            content={"ok": False, "code": "UNSUPPORTED_FORMAT", "message": "Please upload a .wav audio file."},
        )
    with safe_temp_path(suffix=".wav") as tmp_path:
        written = 0
        with safe_open_write(tmp_path) as fh:
            while True:
                chunk = await file.read(1 << 20)
                if not chunk:
                    break
                written += len(chunk)
                if written > MAX_UPLOAD_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={"ok": False, "code": "UPLOAD_TOO_LARGE", "message": f"Upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."},
                    )
                fh.write(chunk)
        # CPU-heavy DSP runs in a worker thread so the event loop (WebSocket, other requests) stays responsive.
        result = await run_in_threadpool(callback, tmp_path)
    if result.get("ok") and isinstance(result.get("metrics"), dict):
        result["metrics"]["file"] = filename
    return JSONResponse(status_code=_status_for(result), content=result)


@app.post("/api/analyze")
async def api_analyze(
    file: UploadFile = File(...),
    genre: str = Form("general"),
    mode: str = Form("mix"),
) -> JSONResponse:
    return await _handle_wav_upload(file, lambda p: analyze_wav(p, genre=genre, mode=mode))


@app.post("/api/distribute")
async def api_distribute(
    file: UploadFile = File(...),
    platform: str = Form("all"),
    genre: str = Form("general"),
) -> JSONResponse:
    return await _handle_wav_upload(file, lambda p: check_distribution_readiness(p, platform=platform, genre=genre))


@app.get("/api/acoustics/wave")
def api_acoustics_wave(freq_hz: float = Query(..., gt=0, allow_inf_nan=False), temp_c: float = Query(20.0, allow_inf_nan=False)) -> JSONResponse:
    res = wave_and_boundary_math(freq_hz=freq_hz, temp_c=temp_c)
    return JSONResponse(status_code=_status_for(res), content=res)


@app.post("/api/acoustics/room-modes")
def api_acoustics_room(payload: RoomModesRequest) -> JSONResponse:
    res = room_modes(payload.length_m, payload.width_m, payload.height_m, temp_c=payload.temp_c)
    return JSONResponse(status_code=_status_for(res), content=res)


@app.get("/api/acoustics/comb")
def api_acoustics_comb(
    delay_ms: float | None = Query(default=None, gt=0, allow_inf_nan=False),
    path_diff_m: float | None = Query(default=None, gt=0, allow_inf_nan=False),
    temp_c: float = Query(20.0, allow_inf_nan=False),
) -> JSONResponse:
    res = comb_filter_and_phase(delay_ms=delay_ms, path_diff_m=path_diff_m, temp_c=temp_c)
    return JSONResponse(status_code=_status_for(res), content=res)


@app.get("/api/acoustics/digital")
def api_acoustics_digital(
    sample_rate: int = Query(44100, gt=0),
    bit_depth: int = Query(24, gt=0),
    buffer_samples: int = Query(256, gt=0),
) -> JSONResponse:
    res = digital_audio_math(sample_rate=sample_rate, bit_depth=bit_depth, buffer_samples=buffer_samples)
    return JSONResponse(status_code=_status_for(res), content=res)


@app.get("/api/acoustics/bpm")
def api_acoustics_bpm(bpm: float = Query(..., ge=20.0, le=400.0, allow_inf_nan=False)) -> JSONResponse:
    res = bpm_timing_grid(bpm=bpm)
    return JSONResponse(status_code=_status_for(res), content=res)


@app.get("/api/acoustics/mic")
def api_acoustics_mic(distance_cm: float = Query(..., gt=0, allow_inf_nan=False), polar_pattern: str = Query("cardioid")) -> JSONResponse:
    res = mic_placement_physics(distance_cm=distance_cm, polar_pattern=polar_pattern)
    return JSONResponse(status_code=_status_for(res), content=res)


@app.get("/api/knowledge/topics")
def api_knowledge_topics() -> dict:
    return {"ok": True, "topics": list_topics()}


@app.get("/api/knowledge/topic/{topic}")
def api_knowledge_topic(topic: str, compact: bool = Query(True)) -> JSONResponse:
    res = get_topic(topic, compact=compact)
    return JSONResponse(status_code=_status_for(res), content=res)


@app.get("/api/knowledge/search")
def api_knowledge_search(q: str = Query(..., min_length=1), limit: int = Query(5, ge=1, le=20)) -> JSONResponse:
    res = search_knowledge(q, limit=limit, compact=True)
    return JSONResponse(status_code=_status_for(res), content=res)


# ---------------------------------------------------------------------------------------------
# Phase 1-6 endpoints (all thin wrappers; logic lives in the modules)
# ---------------------------------------------------------------------------------------------
def _call(name: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
    fn = getattr(bridge, name, None)
    if fn is None:
        return {"ok": False, "code": "NOT_SUPPORTED", "message": f"The active bridge has no '{name}' (pitcherd required)."}
    return fn(*args, **kwargs)


class PluginTarget(BaseModel):
    target: Literal["mixer", "channel"] = "mixer"
    index: int = Field(ge=0, le=125)
    slot: int = Field(default=0, ge=0, le=9)


class SemanticParamRequest(PluginTarget):
    plugin: str = Field(min_length=3, max_length=60)
    param: str = Field(min_length=2, max_length=40)
    value: float = Field(allow_inf_nan=False)
    allow_approximate: bool = True


class DrumRequest(BaseModel):
    channel: int = Field(ge=0, le=125)
    pattern: str = Field(min_length=1, max_length=96)
    pattern_number: int = Field(default=0, ge=0, le=999)


class NotesRequest(BaseModel):
    bpm: float = Field(default=120.0, ge=20.0, le=400.0, allow_inf_nan=False)
    channel: int = Field(default=1, ge=1, le=15)
    melody: str | None = Field(default=None, max_length=2000)
    chords: str | None = Field(default=None, max_length=500)
    beats_per_chord: float = Field(default=4.0, gt=0, le=32, allow_inf_nan=False)
    octave: int = Field(default=4, ge=0, le=8)


class TrackSpec(BaseModel):
    name: str = Field(default="Track", max_length=60)
    channel: int = Field(default=1, ge=1, le=16)
    melody: str | None = Field(default=None, max_length=4000)
    chords: str | None = Field(default=None, max_length=1000)
    beats_per_chord: float = Field(default=4.0, gt=0, le=32, allow_inf_nan=False)
    octave: int = Field(default=4, ge=0, le=8)
    drums: dict[str, str] | None = None
    bars: int = Field(default=1, ge=1, le=64)


class ExportMidRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=80)
    bpm: float = Field(default=120.0, ge=20.0, le=400.0, allow_inf_nan=False)
    meter: Literal["4/4", "3/4", "6/8", "12/8", "5/4", "7/8", "2/4"] = "4/4"
    tracks: list[TrackSpec] = Field(min_length=1, max_length=16)


class EscalationRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class WatchRequest(BaseModel):
    folder: str | None = Field(default=None, max_length=400)


def _events_for(t: TrackSpec | NotesRequest) -> list[Any]:
    ch = t.channel
    if getattr(t, "drums", None):
        return drum_pattern_events(t.drums, bars=t.bars, channel=ch)  # type: ignore[union-attr]
    if t.chords:
        return progression(t.chords, t.beats_per_chord, t.octave, channel=ch)
    if t.melody:
        return melody(t.melody, channel=ch)
    return []


@app.get("/api/state")
def api_state() -> JSONResponse:
    res = _call("get_state")
    return JSONResponse(status_code=200 if res.get("ok") else 503, content=res)


@app.post("/api/fl/replay")
def api_replay() -> JSONResponse:
    res = realtime.handle_utterance("replay")
    return JSONResponse(status_code=200 if res.get("ok") else 503, content=res)


@app.get("/api/fl/plugins/maps")
def api_plugin_maps() -> dict:
    return {"ok": True, "plugins": map_summary()}


@app.post("/api/fl/plugins/discover")
def api_plugin_discover(payload: PluginTarget) -> JSONResponse:
    res = SemanticPluginController(bridge).discover(payload.target, payload.index, payload.slot)
    return JSONResponse(status_code=_status_for(res), content=res)


@app.post("/api/fl/plugins/semantic")
def api_plugin_semantic(payload: SemanticParamRequest) -> JSONResponse:
    res = SemanticPluginController(bridge).set(payload.target, payload.index, payload.slot, payload.plugin, payload.param,
                                               payload.value, allow_approximate=payload.allow_approximate)
    return JSONResponse(status_code=_status_for(res), content=res)


@app.post("/api/fl/drums")
def api_drums(payload: DrumRequest) -> JSONResponse:
    try:
        steps, bits, vels = parse_step_pattern(payload.pattern)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"ok": False, "code": "INVALID_VALUE", "message": str(exc)})
    res = _call("set_grid", payload.channel, bits, vels, payload.pattern_number)
    return JSONResponse(status_code=_status_for(res), content=res)


@app.post("/api/fl/notes")
async def api_notes(payload: NotesRequest) -> JSONResponse:
    try:
        events = _events_for(payload)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"ok": False, "code": "INVALID_VALUE", "message": str(exc)})
    if not events:
        return JSONResponse(status_code=400, content={"ok": False, "code": "EMPTY_INPUT", "message": "Give melody or chords."})
    sender = getattr(bridge, "send_short_raw", None)
    if sender is None:
        return JSONResponse(status_code=503, content={"ok": False, "code": "NOT_SUPPORTED", "message": "pitcherd required."})
    res = await run_in_threadpool(NoteStreamer(sender, payload.bpm).play, events)
    return JSONResponse(status_code=200 if res.get("ok") else 503, content=res)


@app.post("/api/export/mid")
def api_export_mid(payload: ExportMidRequest) -> JSONResponse:
    try:
        tracks = [{"name": t.name, "events": _events_for(t)} for t in payload.tracks]
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"ok": False, "code": "INVALID_VALUE", "message": str(exc)})
    res = write_midi(payload.filename, tracks, payload.bpm, payload.meter)
    return JSONResponse(status_code=_status_for(res), content=res)


@app.post("/api/coach")
async def api_coach(
    file: UploadFile = File(...),
    bpm: float | None = Form(None),
    meter: str = Form("4/4"),
    grid: str = Form("auto"),
    key: str | None = Form(None),
) -> JSONResponse:
    if bpm is not None and not (20.0 <= bpm <= 400.0):
        return JSONResponse(status_code=400, content={"ok": False, "code": "INVALID_BPM", "message": "BPM must be 20..400."})
    return await _handle_wav_upload(file, lambda p: coach_take(p, bpm=bpm, meter=meter, grid=grid, key=key))


@app.post("/api/melody")
async def api_melody(
    file: UploadFile = File(...),
    bpm: float | None = Form(None),
    meter: str = Form("4/4"),
    quantize: str = Form("1/16"),
) -> JSONResponse:
    if bpm is not None and not (20.0 <= bpm <= 400.0):
        return JSONResponse(status_code=400, content={"ok": False, "code": "INVALID_BPM", "message": "BPM must be 20..400."})
    return await _handle_wav_upload(file, lambda p: extract_vocal_melody_and_key(p, bpm=bpm, meter=meter, quantize=quantize))


@app.post("/api/tempo")
async def api_tempo(file: UploadFile = File(...)) -> JSONResponse:
    return await _handle_wav_upload(file, lambda p: estimate_bpm_and_meter(p))


@app.get("/api/live/loopback")
def api_loopback() -> dict:
    return loopback_status()


@app.post("/api/takes/watch")
def api_takes_watch(payload: WatchRequest) -> JSONResponse:
    global _take_watcher
    from .take_watcher import TakeWatcher, default_recorded_dir

    folder = Path(payload.folder) if payload.folder else default_recorded_dir()
    if folder is None or not folder.is_dir():
        return JSONResponse(status_code=404, content={"ok": False, "code": "FOLDER_NOT_FOUND", "message": "FL Audio\\Recorded folder not found; pass its path."})
    if _take_watcher is not None:
        _take_watcher.stop()
    _take_watcher = TakeWatcher(folder)
    return JSONResponse(content=_take_watcher.start())


@app.get("/api/takes")
def api_takes(n: int = Query(5, ge=1, le=50)) -> dict:
    if _take_watcher is None:
        return {"ok": True, "watching": False, "takes": []}
    return {"ok": True, "watching": True, "folder": str(_take_watcher.folder), "takes": _take_watcher.latest(n)}


@app.post("/api/escalation")
def api_escalation(payload: EscalationRequest) -> dict:
    state = realtime._live_state()
    return {"ok": True, "packet": build_escalation_packet(payload.text, state=state)}


def main() -> None:
    import uvicorn

    print(f"FL Studio AI Assistant on http://127.0.0.1:8765  (WebSocket token: {SESSION_TOKEN})")
    uvicorn.run("fl_assistant.server:app", host="127.0.0.1", port=8765, reload=False)


if __name__ == "__main__":
    main()
