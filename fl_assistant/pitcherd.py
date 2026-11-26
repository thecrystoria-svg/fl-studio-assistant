"""pitcherd — the single owner of all FL Studio MIDI handles and the live FLState.

* Owns one persistent ``FLA-Cmd`` midiOut and one ``FLA-State`` midiIn (Windows MME inputs are exclusive,
  so exactly one process may own them). The first process to bind the localhost IPC port becomes the
  owner; every other process (FastAPI server, MCP server, CLI) becomes a thin ``PitcherClient``.
* Reuses ``FLBridge`` for ALL validation/confirmation rules (Phase 0), then sends the validated CC
  sequence as one atomic SysEx v2 ``CC_BATCH`` frame (ACK/NACK matched by ``seq``) when the FL script
  speaks v2, or as CC v1 messages over the persistent port otherwise.
* Never writes files except its IPC discovery token through SafeIO under %LOCALAPPDATA%\\FLAssistant.
"""

from __future__ import annotations

import http.server
import json
import math
import os
import secrets
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Protocol

from . import sysex as sx
from .bridge import CC_MAP, CONTROL_CHANNEL, FLBridge
from .doctor import find_fla_ports
from .midi_io import MidiInPort, MidiOutPort
from .safety import app_data_dir, safe_write_text
from .state import StateStore
from .win_audio_midi import list_midi_ports

DEFAULT_IPC_PORT = 8767
RECONNECT_INTERVAL = 2.0


class Link(Protocol):
    def send_short(self, dword: int) -> dict[str, Any]: ...
    def send_sysex(self, data: bytes) -> dict[str, Any]: ...
    def close(self) -> None: ...


class WinmmLink:
    """Persistent FLA-Cmd out + FLA-State in."""

    def __init__(self, cmd_port_id: int, state_port_id: int | None, on_sysex: Callable[[bytes], None],
                 on_short: Callable[[int, int], None] | None = None, winmm: Any = None) -> None:
        self.out = MidiOutPort(cmd_port_id, winmm=winmm)
        self.inp = MidiInPort(state_port_id, on_sysex, on_short, winmm=winmm) if state_port_id is not None else None

    def open(self) -> dict[str, Any]:
        r = self.out.open()
        if not r["ok"]:
            return r
        if self.inp is not None:
            r2 = self.inp.open()
            if not r2["ok"]:
                self.inp = None
                return {"ok": True, "warning": r2["message"]}
        return {"ok": True}

    @property
    def two_way(self) -> bool:
        return self.inp is not None and self.inp.is_open

    def send_short(self, dword: int) -> dict[str, Any]:
        return self.out.send_short(dword)

    def send_sysex(self, data: bytes) -> dict[str, Any]:
        return self.out.send_sysex(data)

    def close(self) -> None:
        if self.inp is not None:
            self.inp.close()
        self.out.close()


class _Waiter:
    def __init__(self, cmd: int) -> None:
        self.cmd = cmd
        self.event = threading.Event()
        self.frames: list[sx.Frame] = []
        self.sent_at = time.perf_counter()


def _capture_bridge() -> tuple[FLBridge, list[tuple[int, int]]]:
    """An FLBridge whose 'sender' just records the validated (cc, value) sequence."""
    seq: list[tuple[int, int]] = []

    def cap(port: int, dword: int) -> dict[str, Any]:
        seq.append(((dword >> 8) & 0x7F, (dword >> 16) & 0x7F))
        return {"ok": True}

    return FLBridge(sender=cap, port_lister=lambda: {"inputs": [], "outputs": [{"id": 0, "name": "FLA-Cmd", "direction": "out"}]}), seq


class Pitcherd:
    """In-process daemon object. ``link`` may be injected (tests / loopback to a fake FL script)."""

    def __init__(
        self,
        link: Any = None,
        port_lister: Callable[[], dict[str, list[dict[str, Any]]]] = list_midi_ports,
        ack_timeout: float = 0.6,
        clock: Callable[[], float] = time.monotonic,
        winmm: Any = None,
    ) -> None:
        self._link = link
        self._injected = link is not None
        self._port_lister = port_lister
        self._winmm = winmm
        self.ack_timeout = ack_timeout
        self._clock = clock
        self.state = StateStore(clock=clock)
        self._parser = sx.StreamParser()
        self._seq = 0
        self._seq_lock = threading.Lock()
        self._waiters: dict[int, _Waiter] = {}
        self._wlock = threading.Lock()
        self._last_connect_try = -1e9
        self._ports_info: dict[str, Any] = {"mode": "unknown"}
        self._hb_thread: threading.Thread | None = None
        self._hb_stop = threading.Event()
        self.v2 = False
        self.clock_ticks = 0
        if self._injected:
            self.state.update(protocol="cc_v1")

    # ------------------------------------------------------------------ link management
    def connect(self, force: bool = False) -> dict[str, Any]:
        if self._link is not None:
            return {"ok": True}
        now = self._clock()
        if not force and now - self._last_connect_try < RECONNECT_INTERVAL:
            return {"ok": False, "code": "NO_VIRTUAL_MIDI", "message": self._ports_info.get("message", "MIDI ports unavailable.")}
        self._last_connect_try = now
        info = find_fla_ports(self._port_lister())
        self._ports_info = info
        if not info.get("cmd_out"):
            return {"ok": False, "code": "NO_VIRTUAL_MIDI", "message": info["message"]}
        state_id = info["state_in"]["id"] if info.get("state_in") else None
        link = WinmmLink(int(info["cmd_out"]["id"]), state_id, self.feed_sysex, self._on_short, winmm=self._winmm)
        res = link.open()
        if not res["ok"]:
            return res
        self._link = link
        self.state.update(protocol="cc_v1", connected=not link.two_way)
        return {"ok": True, "mode": info["mode"], "two_way": link.two_way}

    def close(self) -> None:
        self._hb_stop.set()
        if self._link is not None and not self._injected:
            self._link.close()
            self._link = None

    def _on_short(self, msg: int, ts: int) -> None:
        if msg & 0xFF == 0xF8:  # MIDI clock from FL (if "send master sync" is enabled on FLA-State)
            self.clock_ticks += 1

    # ------------------------------------------------------------------ inbound
    def feed_sysex(self, data: bytes) -> None:
        for frame in self._parser.feed(data):
            self._on_frame(frame)

    def _on_frame(self, f: sx.Frame) -> None:
        if f.cmd == sx.STATE:
            try:
                fields = sx.decode_state(f.payload)
            except sx.SysExError:
                return
            self.v2 = True
            self.state.update(connected=True, protocol="sysex_v2", **fields)
        elif f.cmd == sx.ACK:
            self.v2 = True
            self.state.update(connected=True, protocol="sysex_v2", last_ack={"seq": f.seq, "cmd": sx.COMMAND_NAMES.get(f.payload[0] if f.payload else 0)})
        elif f.cmd == sx.NACK:
            self.state.update(last_nack={"seq": f.seq, **sx.decode_nack(f.payload)})
        with self._wlock:
            w = self._waiters.get(f.seq)
        if w is not None and f.cmd in (sx.ACK, sx.NACK, sx.PLUGIN_DUMP, sx.PARAM_DISPLAY):
            w.frames.append(f)
            w.event.set()

    # ------------------------------------------------------------------ outbound
    def _next_seq(self) -> int:
        with self._seq_lock:
            self._seq = (self._seq % 127) + 1  # 1..127 (0 is reserved for unsolicited telemetry)
            return self._seq

    def request(self, cmd: int, payload: bytes = b"", timeout: float | None = None) -> dict[str, Any]:
        """Send one atomic SysEx v2 frame and wait for the reply matching its seq."""
        c = self.connect()
        if not c["ok"]:
            return c
        seq = self._next_seq()
        try:
            frame = sx.encode_frame(seq, cmd, payload)
        except sx.SysExError as exc:
            return {"ok": False, "code": "INVALID_VALUE", "message": str(exc)}
        w = _Waiter(cmd)
        with self._wlock:
            self._waiters[seq] = w
        try:
            sent = self._link.send_sysex(frame)
            if not sent.get("ok"):
                return sent
            if not w.event.wait(self.ack_timeout if timeout is None else timeout):
                return {"ok": False, "code": "NO_ACK", "seq": seq, "message": "FL Studio did not answer. Is device_FLAssistant enabled and FLA-State selected as output?"}
            reply = w.frames[0]
            rtt = round((time.perf_counter() - w.sent_at) * 1000, 2)
            if reply.cmd == sx.NACK:
                return {"ok": False, "seq": seq, "rtt_ms": rtt, **sx.decode_nack(reply.payload)}
            return {"ok": True, "seq": seq, "rtt_ms": rtt, "reply": reply}
        finally:
            with self._wlock:
                self._waiters.pop(seq, None)

    def ping(self) -> dict[str, Any]:
        r = self.request(sx.PING)
        if r.get("ok"):
            self.state.update(heartbeat_rtt_ms=r["rtt_ms"], missed_heartbeats=0, connected=True)
            return {"ok": True, "rtt_ms": r["rtt_ms"], "script_version": r["reply"].payload[1] if len(r["reply"].payload) > 1 else None}
        return {k: v for k, v in r.items() if k != "reply"}

    def start_heartbeat(self, interval: float = 2.0, max_missed: int = 3) -> None:
        if self._hb_thread is not None:
            return

        def loop() -> None:
            while not self._hb_stop.wait(interval):
                r = self.ping()
                if not r.get("ok"):
                    missed = self.state.snapshot().missed_heartbeats + 1
                    self.state.update(missed_heartbeats=missed, connected=missed < max_missed and self.state.snapshot().connected)

        self._hb_thread = threading.Thread(target=loop, name="fla-heartbeat", daemon=True)
        self._hb_thread.start()

    def _send_ccs(self, pairs: list[tuple[int, int]]) -> dict[str, Any]:
        """Atomic v2 batch when FL speaks v2, else v1 CCs over the persistent port."""
        c = self.connect()
        if not c["ok"]:
            return c
        if self.v2:
            r = self.request(sx.CC_BATCH, sx.cc_batch(pairs))
            if r.get("ok"):
                return {"ok": True, "via": "sysex_v2", "rtt_ms": r["rtt_ms"], "seq": r["seq"]}
            if r.get("code") != "NO_ACK":
                return {k: v for k, v in r.items() if k != "reply"}
            self.v2 = False  # script stopped answering: fall back to v1 until the next STATE/ACK
        for cc, val in pairs:
            dword = (0xB0 | (CONTROL_CHANNEL - 1)) | (cc << 8) | (val << 16)
            r = self._link.send_short(dword)
            if not r.get("ok"):
                return r
        return {"ok": True, "via": "cc_v1"}

    def _run_validated(self, method: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        bridge, seq = _capture_bridge()
        res = getattr(bridge, method)(*args, **kwargs)
        if not res.get("ok"):
            return res
        sent = self._send_ccs(seq)
        if not sent.get("ok"):
            return sent
        res = dict(res)
        res.pop("port_id", None)
        res.update(via=sent["via"], ccs=len(seq), **({"rtt_ms": sent["rtt_ms"]} if "rtt_ms" in sent else {}))
        return res

    # ------------------------------------------------------------------ FLBridge-compatible API
    def transport_action(self, action: str, enabled: bool = True, value: float | int | None = None, confirmed: bool = False) -> dict[str, Any]:
        return self._run_validated("transport_action", action, enabled=enabled, value=value, confirmed=confirmed)

    def mixer_action(self, track: int, action: str, value: Any = True, dest_track: int | None = None) -> dict[str, Any]:
        return self._run_validated("mixer_action", track, action, value, dest_track=dest_track)

    def channel_action(self, channel: int, action: str, value: Any = True) -> dict[str, Any]:
        return self._run_validated("channel_action", channel, action, value)

    def set_plugin_param(self, track_or_channel: int, slot: int, param_idx: int, value: float, target: str = "mixer") -> dict[str, Any]:
        """v2: one SET_PARAM frame with 16-bit resolution and any param index; v1: CC fallback (0..127)."""
        bridge, _ = _capture_bridge()
        check = bridge.set_plugin_param(track_or_channel, slot, param_idx if param_idx <= 127 else 0, value, target=target)
        if not check.get("ok"):
            return check
        if self.connect().get("ok") and self.v2:
            return self.set_param_exact(target, track_or_channel, slot, param_idx, max(0.0, min(1.0, float(value))))
        if param_idx > 127:
            return {"ok": False, "code": "INVALID_PARAM", "message": "Parameter index > 127 needs the SysEx v2 link (FLA-State)."}
        return self._run_validated("set_plugin_param", track_or_channel, slot, param_idx, value, target=target)

    def set_param_exact(self, target: str, index: int, slot: int, param: int, value_norm: float) -> dict[str, Any]:
        if not (isinstance(value_norm, (int, float)) and math.isfinite(value_norm)):
            return {"ok": False, "code": "INVALID_VALUE", "message": "Value must be finite."}
        if not (0 <= int(param) <= 0xFFFF):
            return {"ok": False, "code": "INVALID_PARAM", "message": "Parameter index out of range."}
        t = sx.TARGET_CHANNEL if str(target).lower() == "channel" else sx.TARGET_MIXER
        s = sx.SLOT_GENERATOR if t == sx.TARGET_CHANNEL else int(slot)
        r = self.request(sx.SET_PARAM, sx.set_param(t, int(index), s, int(param), max(0.0, min(1.0, float(value_norm)))))
        if not r.get("ok"):
            return {k: v for k, v in r.items() if k != "reply"}
        return {"ok": True, "action": "set_param", "target": "channel" if t else "mixer", "index": index, "slot": s,
                "param_idx": param, "value": round(value_norm, 5), "via": "sysex_v2", "rtt_ms": r["rtt_ms"]}

    def replay(self) -> dict[str, Any]:
        """Jump to the song start and play (song_pos 0 + play) as one atomic batch."""
        return self._send_and_wrap([(CC_MAP["song_pos"], 0), (CC_MAP["play"], 127)], "replay")

    def _send_and_wrap(self, pairs: list[tuple[int, int]], label: str) -> dict[str, Any]:
        r = self._send_ccs(pairs)
        return {"ok": True, "action": label, **{k: v for k, v in r.items() if k != "ok"}} if r.get("ok") else r

    def plugin_dump(self, target: str, index: int, slot: int, page: int = 8, max_params: int = 512) -> dict[str, Any]:
        t = sx.TARGET_CHANNEL if str(target).lower() == "channel" else sx.TARGET_MIXER
        s = sx.SLOT_GENERATOR if t == sx.TARGET_CHANNEL else int(slot)
        params: list[dict[str, Any]] = []
        name, total, start = "", None, 0
        while total is None or start < min(total, max_params):
            r = self.request(sx.PLUGIN_DUMP_REQ, sx.plugin_dump_req(t, int(index), s, start, page))
            if not r.get("ok"):
                return {k: v for k, v in r.items() if k != "reply"}
            if r["reply"].cmd != sx.PLUGIN_DUMP:
                return {"ok": False, "code": "BAD_REPLY", "message": "Unexpected reply to plugin dump."}
            d = sx.decode_plugin_dump(r["reply"].payload)
            name, total = d["plugin"], d["total"]
            params += d["params"]
            if not d["params"]:
                break
            start += len(d["params"])
        return {"ok": True, "target": "channel" if t else "mixer", "index": index, "slot": s, "plugin": name, "param_count": total, "params": params}

    def probe_param(self, target: str, index: int, slot: int, param: int, value_norm: float) -> dict[str, Any]:
        t = sx.TARGET_CHANNEL if str(target).lower() == "channel" else sx.TARGET_MIXER
        s = sx.SLOT_GENERATOR if t == sx.TARGET_CHANNEL else int(slot)
        r = self.request(sx.PARAM_PROBE, sx.param_probe(t, int(index), s, int(param), value_norm))
        if not r.get("ok"):
            return {k: v for k, v in r.items() if k != "reply"}
        return {"ok": True, **sx.decode_param_display(r["reply"].payload)}

    def set_grid(self, channel: int, bits: list[int], velocities: list[int] | None = None, pattern: int = 0) -> dict[str, Any]:
        try:
            payload = sx.grid_set(channel, bits, pattern, velocities)
        except sx.SysExError as exc:
            return {"ok": False, "code": "INVALID_VALUE", "message": str(exc)}
        if not self.v2 and not self.connect().get("ok"):
            return {"ok": False, "code": "NO_VIRTUAL_MIDI", "message": self._ports_info.get("message", "")}
        r = self.request(sx.GRID_SET, payload)
        if not r.get("ok"):
            return {k: v for k, v in r.items() if k != "reply"}
        flags = r["reply"].payload[1] if len(r["reply"].payload) > 1 else 0
        return {"ok": True, "action": "grid_set", "channel": channel, "steps": len(bits), "velocities_applied": bool(velocities) and not (flags & 1), "rtt_ms": r["rtt_ms"]}

    def nudge_mixer_db(self, track: int, delta_db: float) -> dict[str, Any]:
        if not (isinstance(delta_db, (int, float)) and math.isfinite(delta_db)):
            return {"ok": False, "code": "INVALID_VALUE", "message": "delta_db must be finite."}
        if not (0 <= int(track) <= 125):
            return {"ok": False, "code": "INVALID_TRACK", "message": "Track must be 0..125."}
        delta = max(-1.0, min(1.0, float(delta_db)))
        r = self.request(sx.MIXER_NUDGE_DB, sx.mixer_nudge_db(int(track), delta))
        if not r.get("ok"):
            return {k: v for k, v in r.items() if k != "reply"}
        return {"ok": True, "action": "mixer_nudge_db", "track": track, "delta_db": delta, "rtt_ms": r["rtt_ms"]}

    def send_short_raw(self, dword: int) -> dict[str, Any]:
        """Note On/Off streaming on channels 1..15 (channel 16 is reserved for control)."""
        if (dword & 0x0F) == CONTROL_CHANNEL - 1 and (dword & 0xF0) in (0x80, 0x90, 0xB0):
            return {"ok": False, "code": "RESERVED_CHANNEL", "message": "MIDI channel 16 is reserved for assistant control."}
        c = self.connect()
        if not c["ok"]:
            return c
        return self._link.send_short(dword)

    def get_state(self) -> dict[str, Any]:
        out = self.state.compact()
        out["ports"] = self._ports_info.get("mode", "injected" if self._injected else "unknown")
        return {"ok": True, "state": out}


# ======================================================================================= IPC / ownership
RPC_METHODS = {
    "transport_action", "mixer_action", "channel_action", "set_plugin_param", "set_param_exact", "replay",
    "plugin_dump", "probe_param", "set_grid", "nudge_mixer_db", "send_short_raw", "get_state", "ping",
}


class _ExclusiveServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = False  # SO_REUSEADDR on Windows would let two owners bind the same port
    daemon_threads = True

    def server_bind(self) -> None:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)  # type: ignore[attr-defined]
        super().server_bind()


def _make_handler(daemon: Pitcherd, token: str) -> type[http.server.BaseHTTPRequestHandler]:
    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a: Any) -> None:  # keep stdout clean (MCP stdio)
            return

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("content-length") or 0)
            if self.path != "/rpc" or length > 1_000_000:
                return self._send(404, {"ok": False, "code": "NOT_FOUND"})
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                return self._send(400, {"ok": False, "code": "BAD_JSON"})
            if not isinstance(body, dict) or not secrets.compare_digest(str(body.get("token", "")), token):
                return self._send(403, {"ok": False, "code": "BAD_TOKEN"})
            method, params = body.get("method"), body.get("params") or {}
            if method not in RPC_METHODS or not isinstance(params, dict):
                return self._send(400, {"ok": False, "code": "BAD_METHOD"})
            try:
                result = getattr(daemon, method)(**params)
            except TypeError as exc:
                result = {"ok": False, "code": "BAD_PARAMS", "message": str(exc)}
            self._send(200, result)

        def _send(self, status: int, obj: dict[str, Any]) -> None:
            data = json.dumps(obj, default=str).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    return Handler


class PitcherClient:
    """Thin client used by every non-owner process. Same method names as Pitcherd."""

    def __init__(self, port: int, token: str, timeout: float = 5.0) -> None:
        self.url = f"http://127.0.0.1:{port}/rpc"
        self.token = token
        self.timeout = timeout

    def _call(self, method: str, **params: Any) -> dict[str, Any]:
        body = json.dumps({"token": self.token, "method": method, "params": params}).encode()
        req = urllib.request.Request(self.url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:  # noqa: S310 - localhost only
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            try:
                return json.loads(exc.read())
            except ValueError:
                return {"ok": False, "code": "PITCHERD_ERROR", "message": str(exc)}
        except (OSError, ValueError) as exc:
            return {"ok": False, "code": "PITCHERD_UNREACHABLE", "message": f"pitcherd not reachable: {exc}"}

    def __getattr__(self, name: str) -> Any:
        if name in RPC_METHODS:
            return lambda *args, **kw: self._call(name, **_bind_args(name, args, kw))
        raise AttributeError(name)


_POSITIONAL = {
    "transport_action": ("action", "enabled", "value", "confirmed"),
    "mixer_action": ("track", "action", "value", "dest_track"),
    "channel_action": ("channel", "action", "value"),
    "set_plugin_param": ("track_or_channel", "slot", "param_idx", "value", "target"),
    "set_param_exact": ("target", "index", "slot", "param", "value_norm"),
    "plugin_dump": ("target", "index", "slot"),
    "probe_param": ("target", "index", "slot", "param", "value_norm"),
    "set_grid": ("channel", "bits", "velocities", "pattern"),
    "nudge_mixer_db": ("track", "delta_db"),
    "send_short_raw": ("dword",),
}


def _bind_args(method: str, args: tuple[Any, ...], kw: dict[str, Any]) -> dict[str, Any]:
    names = _POSITIONAL.get(method, ())
    out = dict(zip(names, args))
    out.update(kw)
    return out


def _token_file():
    return app_data_dir() / "pitcherd.json"


def serve(daemon: Pitcherd, port: int, token: str) -> _ExclusiveServer:
    srv = _ExclusiveServer(("127.0.0.1", port), _make_handler(daemon, token))
    threading.Thread(target=srv.serve_forever, name="pitcherd-ipc", daemon=True).start()
    return srv


_singleton: Any = None
_singleton_lock = threading.Lock()


def get_daemon(port: int | None = None) -> Any:
    """Return the owner Pitcherd (first caller binds the IPC port) or a PitcherClient to it.

    FLA_PITCHERD_PORT=0 -> embedded daemon without IPC (tests / single-process use).
    """
    global _singleton
    with _singleton_lock:
        if _singleton is not None:
            return _singleton
        port = int(os.environ.get("FLA_PITCHERD_PORT", DEFAULT_IPC_PORT)) if port is None else port
        if port == 0:
            _singleton = Pitcherd()
            return _singleton
        token = secrets.token_urlsafe(24)
        daemon = Pitcherd()
        try:
            srv = serve(daemon, port, token)
        except OSError:
            try:
                info = json.loads(_token_file().read_text(encoding="utf-8"))
                _singleton = PitcherClient(int(info["port"]), str(info["token"]))
            except (OSError, ValueError, KeyError):
                _singleton = PitcherClient(port, "")
            return _singleton
        safe_write_text(_token_file(), json.dumps({"port": srv.server_address[1], "token": token, "pid": os.getpid()}))
        daemon.connect(force=True)
        daemon.start_heartbeat()
        _singleton = daemon
        return daemon


def reset_daemon_for_tests() -> None:
    global _singleton
    with _singleton_lock:
        if isinstance(_singleton, Pitcherd):
            _singleton.close()
        _singleton = None


class DaemonProxy:
    """Lazy attribute proxy so importing server/mcp modules never binds ports or opens MIDI."""

    def __getattr__(self, name: str) -> Any:
        return getattr(get_daemon(), name)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="pitcherd — FL Studio MIDI owner daemon")
    ap.add_argument("--port", type=int, default=int(os.environ.get("FLA_PITCHERD_PORT", DEFAULT_IPC_PORT)))
    args = ap.parse_args()
    d = get_daemon(args.port)
    if not isinstance(d, Pitcherd):
        print(json.dumps({"ok": False, "message": "Another pitcherd already owns the MIDI ports.", "state": d.get_state()}))
        return
    print(json.dumps({"ok": True, "ipc_port": args.port, "ports": d._ports_info}))
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        d.close()


if __name__ == "__main__":
    main()
