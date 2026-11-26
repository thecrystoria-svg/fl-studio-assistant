"""High-level FL Studio MIDI control bridge covering Transport, Patterns, Mixer, Channel Rack, and Plugins."""

from __future__ import annotations

import math
from typing import Any, Callable

from .doctor import find_virtual_midi_ports
from .win_audio_midi import encode_midi_cc, list_midi_ports, send_midi_short

CONTROL_CHANNEL = 16  # 1-indexed (0xBF)

# Must match fl_assistant/fl_script/device_FLAssistant.py
CC_MAP = {
    "query_state": 18,
    "ping": 19,
    "play": 20,
    "stop": 21,
    "record": 22,
    "loop_mode": 23,
    "metronome": 24,
    "count_in": 25,
    "overdub": 26,
    "loop_record": 27,
    "undo": 28,
    "save": 29,  # FL saves the project itself; only sent after an explicit user confirmation
    "mixer_select_track": 30,
    "mixer_arm": 31,
    "mixer_mute": 32,
    "mixer_solo": 33,
    "mixer_volume": 34,
    "mixer_pan": 35,
    "mixer_route_dest": 36,
    "mixer_route_toggle": 37,
    "plugin_slot": 40,
    "plugin_param_idx": 41,
    "plugin_param_val": 42,
    "song_pos": 45,
    "pattern_jump": 46,
    "channel_select": 50,
    "channel_mute": 51,
    "channel_solo": 52,
    "channel_volume": 53,
    "channel_pan": 54,
}


# Transport actions that change the project and therefore need an explicit confirmation.
CONFIRM_REQUIRED_ACTIONS = {"undo", "save"}
TRANSPORT_ACTIONS = {"query_state", "ping", "play", "stop", "record", "loop_mode", "metronome", "count_in", "overdub", "loop_record", "undo", "save"}


def _invalid(message: str) -> dict[str, Any]:
    return {"ok": False, "code": "INVALID_VALUE", "message": message}


def _finite_float(value: Any, label: str) -> tuple[float | None, dict[str, Any] | None]:
    """Parse a finite float; NaN/Inf/non-numeric input is rejected instead of being clamped to an extreme."""
    if isinstance(value, bool):
        return float(value), None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None, _invalid(f"{label} must be a number, got {value!r}.")
    if not math.isfinite(out):
        return None, _invalid(f"{label} must be finite, got {value!r}.")
    return out, None


def _as_bool(value: Any, label: str) -> tuple[bool | None, dict[str, Any] | None]:
    if isinstance(value, bool):
        return value, None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            return None, _invalid(f"{label} must be true/false, got {value!r}.")
        return bool(value), None
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"true", "on", "yes", "1"}:
            return True, None
        if v in {"false", "off", "no", "0"}:
            return False, None
    return None, _invalid(f"{label} must be true/false, got {value!r}.")


def needs_confirmation(action: str, enabled: bool = True) -> bool:
    key = action.lower().strip()
    return key in CONFIRM_REQUIRED_ACTIONS or (key == "record" and bool(enabled))


class FLBridge:
    """Sends validated transport, pattern, mixer, channel rack, and plugin commands over virtual MIDI."""

    def __init__(
        self,
        port_id: int | None = None,
        sender: Callable[[int, int], dict[str, Any]] = send_midi_short,
        port_lister: Callable[[], dict[str, list[dict[str, Any]]]] = list_midi_ports,
    ) -> None:
        self._explicit_port_id = port_id
        self._sender = sender
        self._port_lister = port_lister

    def _resolve_port(self) -> tuple[int | None, dict[str, Any] | None]:
        if self._explicit_port_id is not None:
            return self._explicit_port_id, None
        ports = self._port_lister()
        picked = find_virtual_midi_ports(ports).get("out_port")
        if picked is None:
            return None, {
                "ok": False,
                "code": "NO_VIRTUAL_MIDI",
                "message": "No loopMIDI / FLAssistant virtual MIDI output port found. Open loopMIDI and create a port named FLAssistant.",
            }
        return int(picked["id"]), None

    def _send_cc(self, cc: int, value: int, label: str) -> dict[str, Any]:
        port_id, err = self._resolve_port()
        if err is not None or port_id is None:
            return err or {"ok": False, "code": "NO_VIRTUAL_MIDI", "message": "MIDI port missing."}
        sent_value = max(0, min(127, int(value)))
        dword = encode_midi_cc(CONTROL_CHANNEL, cc, sent_value)
        res = self._sender(port_id, dword)
        if not res.get("ok"):
            return res
        return {"ok": True, "action": label, "cc": cc, "value": sent_value, "port_id": port_id}

    def transport_action(
        self,
        action: str,
        enabled: bool = True,
        value: float | int | None = None,
        confirmed: bool = False,
    ) -> dict[str, Any]:
        """Execute transport actions: play, stop, record, undo, save, metronome, count_in, loop_mode, song_pos, pattern_jump, ping.

        ``record`` (enabled), ``undo`` and ``save`` change the project, so they require ``confirmed=True``.
        """
        key = str(action).lower().strip()
        if key == "pattern_jump":
            raw = 1 if value is None else value
            num, err = _finite_float(raw, "Pattern number")
            if err is not None or num is None or num != int(num) or not (1 <= int(num) <= 127):
                return {"ok": False, "code": "INVALID_PATTERN", "message": "Pattern number must be a whole number 1..127."}
            pat = int(num)
            return self._send_cc(CC_MAP["pattern_jump"], pat, f"pattern_{pat}")
        if key == "song_pos":
            pos, err = _finite_float(0.0 if value is None else value, "Song position")
            if err is not None or pos is None:
                return err or _invalid("Song position must be a number.")
            pos = max(0.0, min(1.0, pos))
            return self._send_cc(CC_MAP["song_pos"], round(pos * 127), "song_pos")

        if key not in TRANSPORT_ACTIONS:
            return {"ok": False, "code": "INVALID_ACTION", "message": f"Unknown transport action '{action}'."}
        on, err = _as_bool(enabled, "enabled")
        if err is not None or on is None:
            return err or _invalid("enabled must be true/false.")
        if key == "play" and not on:
            return {"ok": False, "code": "INVALID_ACTION", "message": "play with enabled=False is not allowed; use 'stop'."}
        if needs_confirmation(key, on) and not confirmed:
            return {
                "ok": False,
                "code": "CONFIRMATION_REQUIRED",
                "action": key,
                "message": f"'{key}' changes your FL Studio project; repeat with confirmation to proceed.",
            }
        return self._send_cc(CC_MAP[key], 127 if on else 0, key)

    def mixer_action(self, track: int, action: str, value: float | bool = True, dest_track: int | None = None) -> dict[str, Any]:
        """Select a mixer track and apply arm, mute, solo, volume (0..1), pan (-1..1), or route_to."""
        if not (0 <= track <= 125):
            return {"ok": False, "code": "INVALID_TRACK", "message": f"Track must be 0..125, got {track}."}

        key = str(action).lower().strip()
        if key not in {"arm", "mute", "solo", "volume", "pan", "route_to", "select"}:
            return {"ok": False, "code": "INVALID_ACTION", "message": f"Unknown mixer action '{action}'."}
        # Validate the value BEFORE sending anything, so a bad value never leaves FL half-updated.
        flag: bool | None = None
        num: float | None = None
        dest = 0
        if key in {"arm", "mute", "solo", "route_to"}:
            flag, err = _as_bool(value, f"{key} value")
            if err is not None:
                return err
        elif key in {"volume", "pan"}:
            num, err = _finite_float(value, f"{key} value")
            if err is not None:
                return err
        if key == "route_to":
            dest = int(dest_track if dest_track is not None else 0)
            if not (0 <= dest <= 125):
                return {"ok": False, "code": "INVALID_TRACK", "message": "Destination track must be 0..125."}

        sel = self._send_cc(CC_MAP["mixer_select_track"], track, f"select_track_{track}")
        if not sel.get("ok") or key == "select":
            return sel
        if key in {"arm", "mute", "solo"}:
            return self._send_cc(CC_MAP[f"mixer_{key}"], 127 if flag else 0, f"track_{track}_{key}")
        if key == "volume":
            lvl = max(0.0, min(1.0, float(num)))
            return self._send_cc(CC_MAP["mixer_volume"], round(lvl * 127), f"track_{track}_volume")
        if key == "pan":
            pan = max(-1.0, min(1.0, float(num)))
            cc_val = max(0, min(127, round((pan * 63) + 64)))
            return self._send_cc(CC_MAP["mixer_pan"], cc_val, f"track_{track}_pan")
        r1 = self._send_cc(CC_MAP["mixer_route_dest"], dest, f"route_dest_{dest}")
        if not r1.get("ok"):
            return r1
        return self._send_cc(CC_MAP["mixer_route_toggle"], 127 if flag else 0, f"route_{track}_to_{dest}")

    def channel_action(self, channel: int, action: str, value: float | bool = True) -> dict[str, Any]:
        """Control a Channel Rack instrument/sample (0..125): select, mute, solo, volume (0..1), pan (-1..1)."""
        if not (0 <= channel <= 125):
            return {"ok": False, "code": "INVALID_CHANNEL", "message": f"Channel must be 0..125, got {channel}."}

        key = str(action).lower().strip()
        if key not in {"mute", "solo", "volume", "pan", "select"}:
            return {"ok": False, "code": "INVALID_ACTION", "message": f"Unknown channel action '{action}'."}
        flag: bool | None = None
        num: float | None = None
        if key in {"mute", "solo"}:
            flag, err = _as_bool(value, f"{key} value")
            if err is not None:
                return err
        elif key in {"volume", "pan"}:
            num, err = _finite_float(value, f"{key} value")
            if err is not None:
                return err

        sel = self._send_cc(CC_MAP["channel_select"], channel, f"select_channel_{channel}")
        if not sel.get("ok") or key == "select":
            return sel
        if key in {"mute", "solo"}:
            return self._send_cc(CC_MAP[f"channel_{key}"], 127 if flag else 0, f"channel_{channel}_{key}")
        if key == "volume":
            lvl = max(0.0, min(1.0, float(num)))
            return self._send_cc(CC_MAP["channel_volume"], round(lvl * 127), f"channel_{channel}_volume")
        pan = max(-1.0, min(1.0, float(num)))
        cc_val = max(0, min(127, round((pan * 63) + 64)))
        return self._send_cc(CC_MAP["channel_pan"], cc_val, f"channel_{channel}_pan")

    def set_plugin_param(
        self,
        track_or_channel: int,
        slot: int,
        param_idx: int,
        value: float,
        target: str = "mixer",
    ) -> dict[str, Any]:
        """Set a normalized parameter (0.0..1.0) on a pre-loaded Mixer FX slot (0..9) or Channel generator (target='channel')."""
        if not (0 <= track_or_channel <= 125):
            return {"ok": False, "code": "INVALID_INDEX", "message": "Track/Channel index must be 0..125."}
        if not (0 <= param_idx <= 127):
            return {"ok": False, "code": "INVALID_PARAM", "message": "Parameter index must be 0..127."}

        num, err = _finite_float(value, "Parameter value")
        if err is not None or num is None:
            return err or _invalid("Parameter value must be a number.")
        value = max(0.0, min(1.0, num))
        is_channel = str(target).lower().strip() == "channel"
        if not is_channel and not (0 <= slot <= 9):
            return {"ok": False, "code": "INVALID_SLOT", "message": "Mixer slot must be 0..9."}

        select_cc = "channel_select" if is_channel else "mixer_select_track"
        slot_cc_val = 127 if is_channel else slot
        norm_cc_val = round(max(0.0, min(1.0, float(value))) * 127)

        for cc_name, cc_val, label in [
            (select_cc, track_or_channel, "select_target"),
            ("plugin_slot", slot_cc_val, "select_slot"),
            ("plugin_param_idx", param_idx, "select_param"),
            ("plugin_param_val", norm_cc_val, "set_param"),
        ]:
            res = self._send_cc(CC_MAP[cc_name], cc_val, label)
            if not res.get("ok"):
                return res

        return {
            "ok": True,
            "action": "set_plugin_param",
            "target": "channel" if is_channel else "mixer",
            "index": track_or_channel,
            "slot": -1 if is_channel else slot,
            "param_idx": param_idx,
            "value": round(max(0.0, min(1.0, float(value))), 4),
        }
