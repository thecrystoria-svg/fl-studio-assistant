"""SysEx v2 wire protocol between the host (pitcherd) and the FL Studio controller script.

Frame:  F0 7D 46 4C <ver=2> <seq> <cmd> <payload packed 8-to-7> <checksum> F7

* ``7D`` is the MIDI "non-commercial / educational" manufacturer id; ``46 4C`` = "FL".
* ``seq`` (0..127) is echoed in ACK/NACK so the host can match replies to requests.
* ``payload`` is arbitrary bytes, packed 8-to-7 (each group of up to 7 bytes is preceded by one byte that
  carries their high bits), so every data byte on the wire is < 0x80.
* ``checksum`` = (ver + seq + cmd + sum(packed payload)) & 0x7F.

Only integers are used (no floats/struct) so the FL-side copy of this codec in
``fl_script/device_FLAssistant.py`` works with FL's minimal embedded Python. ``tests/test_phase1_sysex.py``
proves both implementations produce identical bytes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

SYSEX_START = 0xF0
SYSEX_END = 0xF7
MANUFACTURER = 0x7D
MAGIC = (0x46, 0x4C)
VERSION = 2
HEADER = bytes([SYSEX_START, MANUFACTURER, *MAGIC])
MAX_FRAME_BYTES = 1024  # matches the host MIDI-in buffer size

# Command ids (host -> FL unless noted)
PING = 0x01
ACK = 0x02  # FL -> host: payload [acked_cmd, flags]
NACK = 0x03  # FL -> host: payload [acked_cmd, error_code, str]
CC_BATCH = 0x10  # payload [cc, val]*   -- applied atomically inside one OnSysEx call
SET_PARAM = 0x11  # payload target, index, slot, param u16, value u16 (0..65535 normalised)
PLUGIN_DUMP_REQ = 0x12  # payload target, index, slot, start u16, count u8
PARAM_PROBE = 0x13  # payload target, index, slot, param u16, value u16 -> PARAM_DISPLAY
GRID_SET = 0x14  # payload channel, pattern u16 (0=current), steps, mask bytes, has_vel, [vel]*steps
MIXER_NUDGE_DB = 0x16  # payload track, delta centi-dB (signed i16)
STATE = 0x20  # FL -> host telemetry
PLUGIN_DUMP = 0x22  # FL -> host: target, index, slot, total u16, start u16, name str, n, (param u16, str)*n
PARAM_DISPLAY = 0x23  # FL -> host: param u16, value u16, display str

COMMAND_NAMES = {
    PING: "ping", ACK: "ack", NACK: "nack", CC_BATCH: "cc_batch", SET_PARAM: "set_param",
    PLUGIN_DUMP_REQ: "plugin_dump_req", PARAM_PROBE: "param_probe", GRID_SET: "grid_set",
    MIXER_NUDGE_DB: "mixer_nudge_db", STATE: "state", PLUGIN_DUMP: "plugin_dump", PARAM_DISPLAY: "param_display",
}

# NACK error codes (shared with the FL script)
ERR_UNKNOWN_CMD = 1
ERR_BAD_PAYLOAD = 2
ERR_API_UNAVAILABLE = 3
ERR_NO_PLUGIN = 4
ERR_UNHANDLED_CC = 5
ERR_EXCEPTION = 6
ERROR_NAMES = {
    ERR_UNKNOWN_CMD: "UNKNOWN_CMD", ERR_BAD_PAYLOAD: "BAD_PAYLOAD", ERR_API_UNAVAILABLE: "API_UNAVAILABLE",
    ERR_NO_PLUGIN: "NO_PLUGIN", ERR_UNHANDLED_CC: "UNHANDLED_CC", ERR_EXCEPTION: "SCRIPT_EXCEPTION",
}

TARGET_MIXER = 0
TARGET_CHANNEL = 1
SLOT_GENERATOR = 127  # "slot" value meaning the channel's generator plugin (FL slotIndex -1)


class SysExError(ValueError):
    pass


# ----------------------------------------------------------------------------------- 8-to-7 packing
def pack7(data: bytes | Iterable[int]) -> bytes:
    raw = bytes(data)
    out = bytearray()
    for i in range(0, len(raw), 7):
        chunk = raw[i : i + 7]
        msb = 0
        for j, b in enumerate(chunk):
            if b & 0x80:
                msb |= 1 << j
        out.append(msb)
        out.extend(b & 0x7F for b in chunk)
    return bytes(out)


def unpack7(data: bytes | Iterable[int]) -> bytes:
    raw = bytes(data)
    out = bytearray()
    i = 0
    while i < len(raw):
        msb = raw[i]
        chunk = raw[i + 1 : i + 8]
        if msb & 0x80 or any(b & 0x80 for b in chunk):
            raise SysExError("Packed payload contains a byte >= 0x80.")
        if not chunk:
            raise SysExError("Dangling 8-to-7 group header.")
        for j, b in enumerate(chunk):
            out.append(b | (0x80 if msb & (1 << j) else 0))
        i += 1 + len(chunk)
    return bytes(out)


def checksum(ver: int, seq: int, cmd: int, packed: bytes) -> int:
    return (ver + seq + cmd + sum(packed)) & 0x7F


@dataclass(frozen=True)
class Frame:
    ver: int
    seq: int
    cmd: int
    payload: bytes

    @property
    def name(self) -> str:
        return COMMAND_NAMES.get(self.cmd, f"0x{self.cmd:02X}")


def encode_frame(seq: int, cmd: int, payload: bytes = b"") -> bytes:
    if not (0 <= seq <= 127 and 0 <= cmd <= 127):
        raise SysExError("seq and cmd must be 0..127.")
    packed = pack7(payload)
    frame = HEADER + bytes([VERSION, seq, cmd]) + packed + bytes([checksum(VERSION, seq, cmd, packed), SYSEX_END])
    if len(frame) > MAX_FRAME_BYTES:
        raise SysExError(f"Frame of {len(frame)} bytes exceeds {MAX_FRAME_BYTES}.")
    return frame


def is_v2_frame(raw: bytes) -> bool:
    return len(raw) >= 9 and raw[:4] == HEADER and raw[4] == VERSION and raw[-1] == SYSEX_END


def decode_frame(raw: bytes) -> Frame:
    raw = bytes(raw)
    if not is_v2_frame(raw):
        raise SysExError("Not an FLAssistant SysEx v2 frame.")
    ver, seq, cmd = raw[4], raw[5], raw[6]
    packed, chk = raw[7:-2], raw[-2]
    if any(b & 0x80 for b in raw[4:-1]):
        raise SysExError("Data byte >= 0x80 inside frame.")
    if checksum(ver, seq, cmd, packed) != chk:
        raise SysExError("Checksum mismatch.")
    return Frame(ver, seq, cmd, unpack7(packed))


class StreamParser:
    """Reassembles SysEx frames from arbitrary MIDI-in buffer chunks; ignores foreign/v1 frames."""

    def __init__(self, max_len: int = MAX_FRAME_BYTES) -> None:
        self._buf = bytearray()
        self._in = False
        self.max_len = max_len
        self.errors = 0

    def feed(self, data: bytes) -> list[Frame]:
        frames: list[Frame] = []
        for b in bytes(data):
            if b == SYSEX_START:
                self._buf = bytearray([b])
                self._in = True
                continue
            if not self._in:
                continue
            self._buf.append(b)
            if b == SYSEX_END:
                self._in = False
                raw = bytes(self._buf)
                if is_v2_frame(raw):
                    try:
                        frames.append(decode_frame(raw))
                    except SysExError:
                        self.errors += 1
            elif len(self._buf) > self.max_len:
                self._in = False
                self.errors += 1
        return frames


# ----------------------------------------------------------------------------------- field helpers
def u16(v: int) -> bytes:
    v = int(v)
    if not 0 <= v <= 0xFFFF:
        raise SysExError(f"u16 out of range: {v}")
    return v.to_bytes(2, "little")


def i16(v: int) -> bytes:
    v = int(v)
    if not -0x8000 <= v <= 0x7FFF:
        raise SysExError(f"i16 out of range: {v}")
    return (v & 0xFFFF).to_bytes(2, "little")


def read_u16(b: bytes, i: int) -> int:
    return int.from_bytes(b[i : i + 2], "little")


def read_i16(b: bytes, i: int) -> int:
    v = read_u16(b, i)
    return v - 0x10000 if v & 0x8000 else v


def string(s: str, max_len: int = 64) -> bytes:
    data = str(s).encode("utf-8")[:max_len]
    return bytes([len(data)]) + data


def read_string(b: bytes, i: int) -> tuple[str, int]:
    n = b[i]
    return b[i + 1 : i + 1 + n].decode("utf-8", errors="replace"), i + 1 + n


def norm_to_u16(x: float) -> int:
    return max(0, min(0xFFFF, round(float(x) * 0xFFFF)))


def u16_to_norm(v: int) -> float:
    return v / 0xFFFF


# ----------------------------------------------------------------------------------- payload builders
def cc_batch(pairs: Iterable[tuple[int, int]]) -> bytes:
    out = bytearray()
    for cc, val in pairs:
        if not (0 <= cc <= 127 and 0 <= val <= 127):
            raise SysExError("CC/value must be 0..127.")
        out += bytes([cc, val])
    if not out:
        raise SysExError("Empty CC batch.")
    return bytes(out)


def set_param(target: int, index: int, slot: int, param: int, value_norm: float) -> bytes:
    return bytes([target, index, slot]) + u16(param) + u16(norm_to_u16(value_norm))


def plugin_dump_req(target: int, index: int, slot: int, start: int = 0, count: int = 8) -> bytes:
    return bytes([target, index, slot]) + u16(start) + bytes([max(1, min(16, count))])


def param_probe(target: int, index: int, slot: int, param: int, value_norm: float) -> bytes:
    return bytes([target, index, slot]) + u16(param) + u16(norm_to_u16(value_norm))


def grid_set(channel: int, steps_bits: list[int], pattern: int = 0, velocities: list[int] | None = None) -> bytes:
    steps = len(steps_bits)
    if not (1 <= steps <= 64):
        raise SysExError("Grid must have 1..64 steps.")
    if not (0 <= channel <= 125):
        raise SysExError("Channel must be 0..125.")
    mask = bytearray((steps + 7) // 8)
    for i, bit in enumerate(steps_bits):
        if bit:
            mask[i // 8] |= 1 << (i % 8)
    out = bytes([channel]) + u16(pattern) + bytes([steps]) + bytes(mask)
    if velocities is not None:
        if len(velocities) != steps or any(not 0 <= v <= 127 for v in velocities):
            raise SysExError("Velocities must be one 0..127 value per step.")
        out += bytes([1]) + bytes(velocities)
    else:
        out += bytes([0])
    return out


def parse_grid_set(p: bytes) -> dict[str, Any]:
    ch, pat, steps = p[0], read_u16(p, 1), p[3]
    nmask = (steps + 7) // 8
    mask = p[4 : 4 + nmask]
    bits = [1 if mask[i // 8] & (1 << (i % 8)) else 0 for i in range(steps)]
    has_vel = p[4 + nmask]
    vel = list(p[5 + nmask : 5 + nmask + steps]) if has_vel else None
    return {"channel": ch, "pattern": pat, "steps": steps, "bits": bits, "velocities": vel}


def mixer_nudge_db(track: int, delta_db: float) -> bytes:
    return bytes([track]) + i16(round(float(delta_db) * 100))


# ----------------------------------------------------------------------------------- telemetry
STATE_FLAGS = ("playing", "recording", "metronome", "count_in", "song_mode", "overdub", "loop_record")


def encode_state(s: dict[str, Any]) -> bytes:
    """Fixed little-endian layout shared with the FL script (ints only)."""
    flags = 0
    for i, key in enumerate(STATE_FLAGS):
        if s.get(key):
            flags |= 1 << i
    tempo_milli = max(0, min(0xFFFFFF, round(float(s.get("tempo", 0.0)) * 1000)))
    return (
        bytes([flags, int(s.get("track", 0)) & 0x7F, int(s.get("channel", 0)) & 0x7F])
        + u16(int(s.get("pattern", 1)))
        + tempo_milli.to_bytes(3, "little")
        + bytes([int(s.get("meter_num", 4)) & 0xFF, int(s.get("meter_den", 4)) & 0xFF])
        + u16(max(0, min(0xFFFF, round(float(s.get("peak_l", 0.0)) * 10000))))
        + u16(max(0, min(0xFFFF, round(float(s.get("peak_r", 0.0)) * 10000))))
        + u16(max(0, min(10000, round(float(s.get("song_pos", 0.0)) * 10000))))
        + bytes([int(s.get("script_version", 2)) & 0xFF])
    )


def decode_state(p: bytes) -> dict[str, Any]:
    if len(p) < 17:
        raise SysExError("STATE payload too short.")
    flags = p[0]
    out: dict[str, Any] = {k: bool(flags & (1 << i)) for i, k in enumerate(STATE_FLAGS)}
    out.update(
        track=p[1],
        channel=p[2],
        pattern=read_u16(p, 3),
        tempo=int.from_bytes(p[5:8], "little") / 1000.0,
        meter_num=p[8],
        meter_den=p[9],
        peak_l=read_u16(p, 10) / 10000.0,
        peak_r=read_u16(p, 12) / 10000.0,
        song_pos=read_u16(p, 14) / 10000.0,
        script_version=p[16],
    )
    return out


def decode_plugin_dump(p: bytes) -> dict[str, Any]:
    target, index, slot = p[0], p[1], p[2]
    total, start = read_u16(p, 3), read_u16(p, 5)
    name, i = read_string(p, 7)
    n = p[i]
    i += 1
    params = []
    for _ in range(n):
        idx = read_u16(p, i)
        pname, i = read_string(p, i + 2)
        params.append({"index": idx, "name": pname})
    return {"target": target, "index": index, "slot": slot, "total": total, "start": start, "plugin": name, "params": params}


def decode_param_display(p: bytes) -> dict[str, Any]:
    text, _ = read_string(p, 4)
    return {"param": read_u16(p, 0), "value": u16_to_norm(read_u16(p, 2)), "display": text}


def decode_nack(p: bytes) -> dict[str, Any]:
    msg, _ = read_string(p, 2) if len(p) > 2 else ("", 0)
    return {"cmd": p[0] if p else None, "code": ERROR_NAMES.get(p[1] if len(p) > 1 else 0, "UNKNOWN"), "message": msg}
