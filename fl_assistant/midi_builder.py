"""MIDI beat, chord and melody builder.

* Drums: step patterns ("x...x...X...x...") -> bit masks + velocities for the FL script's
  ``channels.setGridBit`` (SysEx GRID_SET).
* Live audition: ``NoteStreamer`` sends Note On/Off on MIDI channels 1-15 through the FLA-Cmd port;
  FL routes them to the selected channel (the script leaves non-control channels unhandled).
* Commit: ``write_midi`` is a pure-Python Standard MIDI File (type 1) writer that only writes through
  SafeIO into the export folder (%LOCALAPPDATA%\\FLAssistant\\exports by default) — drag the file into
  FL's Piano roll / Playlist yourself. ``read_midi`` parses it back (round-trip tests).
"""

from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .safety import FLWriteBlocked, export_dir, safe_mkdir, safe_write_bytes

NOTE_INDEX = {"C": 0, "C#": 1, "DB": 1, "D": 2, "D#": 3, "EB": 3, "E": 4, "F": 5, "F#": 6, "GB": 6, "G": 7, "G#": 8,
              "AB": 8, "A": 9, "A#": 10, "BB": 10, "B": 11}
CHORD_QUALITIES = {
    "": [0, 4, 7], "maj": [0, 4, 7], "m": [0, 3, 7], "min": [0, 3, 7], "dim": [0, 3, 6], "aug": [0, 4, 8],
    "sus2": [0, 2, 7], "sus4": [0, 5, 7], "7": [0, 4, 7, 10], "maj7": [0, 4, 7, 11], "m7": [0, 3, 7, 10],
    "dim7": [0, 3, 6, 9], "m7b5": [0, 3, 6, 10], "6": [0, 4, 7, 9], "m6": [0, 3, 7, 9], "add9": [0, 4, 7, 14],
    "9": [0, 4, 7, 10, 14], "5": [0, 7],
}
GM_DRUMS = {"kick": 36, "snare": 38, "clap": 39, "rim": 37, "hat": 42, "closed_hat": 42, "open_hat": 46,
            "tom_low": 45, "tom_mid": 47, "tom_high": 50, "crash": 49, "ride": 51, "perc": 56}


@dataclass(frozen=True)
class NoteEvent:
    start_beat: float
    duration_beats: float
    note: int
    velocity: int = 100
    channel: int = 1  # 1..16 (16 is reserved for assistant control when streaming)

    def validate(self) -> None:
        if not (0 <= self.note <= 127 and 1 <= self.velocity <= 127 and 1 <= self.channel <= 16):
            raise ValueError(f"Bad note event {self}.")
        if not (math.isfinite(self.start_beat) and math.isfinite(self.duration_beats)) or self.start_beat < 0 or self.duration_beats <= 0:
            raise ValueError(f"Bad timing in {self}.")


# --------------------------------------------------------------------------------------- parsing helpers
def note_number(name: str) -> int:
    m = re.fullmatch(r"\s*([A-Ga-g])([#bB]?)(-?\d)\s*", str(name))
    if not m:
        raise ValueError(f"Bad note name '{name}' (use e.g. C4, F#3, Bb2).")
    key = (m.group(1) + m.group(2)).upper()
    n = (int(m.group(3)) + 1) * 12 + NOTE_INDEX[key]
    if not 0 <= n <= 127:
        raise ValueError(f"Note {name} out of MIDI range.")
    return n


def chord_notes(symbol: str, octave: int = 4) -> list[int]:
    m = re.fullmatch(r"\s*([A-Ga-g])([#b]?)([A-Za-z0-9]*)(?:/([A-Ga-g][#b]?))?\s*", str(symbol))
    if not m:
        raise ValueError(f"Bad chord '{symbol}'.")
    root = NOTE_INDEX[(m.group(1) + m.group(2)).upper()] + (octave + 1) * 12
    qual = m.group(3)
    if qual not in CHORD_QUALITIES:
        raise ValueError(f"Unsupported chord quality '{qual}'. Supported: {sorted(k for k in CHORD_QUALITIES if k)}")
    notes = [root + i for i in CHORD_QUALITIES[qual]]
    if m.group(4):
        bass = NOTE_INDEX[m.group(4).upper()] + octave * 12
        while bass >= notes[0]:
            bass -= 12
        notes = [bass] + notes
    return notes


def progression(symbols: str | list[str], beats_per_chord: float = 4.0, octave: int = 4, velocity: int = 90, channel: int = 1) -> list[NoteEvent]:
    chords = symbols.split() if isinstance(symbols, str) else list(symbols)
    out = []
    for i, ch in enumerate(chords):
        for n in chord_notes(ch, octave):
            out.append(NoteEvent(i * beats_per_chord, beats_per_chord, n, velocity, channel))
    return out


def melody(spec: str, velocity: int = 100, channel: int = 1) -> list[NoteEvent]:
    """'C4:1 E4:0.5 r:0.5 G4:2' -> sequential note events (r = rest)."""
    out, t = [], 0.0
    for tok in spec.split():
        name, _, dur = tok.partition(":")
        d = float(dur or 1)
        if name.lower() != "r":
            out.append(NoteEvent(t, d, note_number(name), velocity, channel))
        t += d
    return out


def bass_808(roots: str | list[str], pattern: str = "x..x..x.x.......", octave: int = 1, steps_per_beat: int = 4, channel: int = 2) -> list[NoteEvent]:
    """808/bass line: one root per bar, notes on the 'x' steps, held until the next hit."""
    roots = roots.split() if isinstance(roots, str) else list(roots)
    steps, bits, vels = parse_step_pattern(pattern)
    hits = [i for i, b in enumerate(bits) if b]
    out = []
    for bar, r in enumerate(roots):
        root = chord_notes(r, octave)[0]
        for j, i in enumerate(hits):
            nxt = hits[j + 1] if j + 1 < len(hits) else steps
            out.append(NoteEvent(bar * steps / steps_per_beat + i / steps_per_beat, (nxt - i) / steps_per_beat, root, vels[i], channel))
    return out


def parse_step_pattern(pattern: str) -> tuple[int, list[int], list[int]]:
    """'X' accent (127), 'x' hit (100), 'o' ghost (60), '.'/'-'/'_' rest. Spaces and '|' are ignored."""
    p = re.sub(r"[\s|]", "", pattern)
    if not 1 <= len(p) <= 64:
        raise ValueError("Pattern must have 1..64 steps.")
    vel_map = {"X": 127, "x": 100, "o": 60}
    bits, vels = [], []
    for ch in p:
        if ch in vel_map:
            bits.append(1)
            vels.append(vel_map[ch])
        elif ch in ".-_":
            bits.append(0)
            vels.append(0)
        else:
            raise ValueError(f"Bad step character '{ch}'.")
    return len(p), bits, vels


def drum_pattern_events(patterns: dict[str, str], bars: int = 1, steps_per_beat: int = 4, channel: int = 10) -> list[NoteEvent]:
    out = []
    for drum, pat in patterns.items():
        note = GM_DRUMS.get(drum.lower())
        if note is None:
            note = note_number(drum) if re.match(r"[A-Ga-g]", drum) else int(drum)
        steps, bits, vels = parse_step_pattern(pat)
        for b in range(bars):
            for i, (bit, v) in enumerate(zip(bits, vels)):
                if bit:
                    out.append(NoteEvent((b * steps + i) / steps_per_beat, 1 / steps_per_beat, note, v, channel))
    return out


# --------------------------------------------------------------------------------------- SMF writer / reader
def _vlq(n: int) -> bytes:
    if n < 0:
        raise ValueError("negative delta")
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def _chunk(tag: bytes, data: bytes) -> bytes:
    return tag + len(data).to_bytes(4, "big") + data


def build_midi_bytes(tracks: list[dict[str, Any]], bpm: float = 120.0, meter: str = "4/4", ppq: int = 480) -> bytes:
    if not (math.isfinite(bpm) and 20 <= bpm <= 400):
        raise ValueError("BPM must be 20..400.")
    num, den = (int(v) for v in meter.split("/"))
    tempo_us = round(60_000_000 / bpm)
    conductor = (
        b"\x00\xff\x51\x03" + tempo_us.to_bytes(3, "big")
        + b"\x00\xff\x58\x04" + bytes([num, int(math.log2(den)), 24, 8])
        + b"\x00\xff\x2f\x00"
    )
    chunks = [_chunk(b"MTrk", conductor)]
    for tr in tracks:
        evs: list[tuple[int, int, bytes]] = []
        for e in tr.get("events", []):
            e.validate()
            ch = e.channel - 1
            on = round(e.start_beat * ppq)
            off = round((e.start_beat + e.duration_beats) * ppq)
            evs.append((off, 0, bytes([0x80 | ch, e.note, 0])))  # note-offs sort before note-ons at the same tick
            evs.append((on, 1, bytes([0x90 | ch, e.note, e.velocity])))
        evs.sort(key=lambda z: (z[0], z[1]))
        name = str(tr.get("name", "Track")).encode("utf-8")[:120]
        data = b"\x00\xff\x03" + _vlq(len(name)) + name
        last = 0
        for tick, _, msg in evs:
            data += _vlq(tick - last) + msg
            last = tick
        data += b"\x00\xff\x2f\x00"
        chunks.append(_chunk(b"MTrk", data))
    header = _chunk(b"MThd", (1).to_bytes(2, "big") + len(chunks).to_bytes(2, "big") + ppq.to_bytes(2, "big"))
    return header + b"".join(chunks)


def write_midi(filename: str, tracks: list[dict[str, Any]], bpm: float = 120.0, meter: str = "4/4", ppq: int = 480,
               folder: str | Path | None = None) -> dict[str, Any]:
    """Write a .mid via SafeIO into the export folder. FL folders are refused by the safety policy."""
    name = Path(str(filename)).name
    if not name.lower().endswith(".mid"):
        name += ".mid"
    if not re.fullmatch(r"[\w\- .()]+\.mid", name, re.I):
        return {"ok": False, "code": "INVALID_FILENAME", "message": "Use letters, digits, spaces, - _ . ( ) only."}
    try:
        data = build_midi_bytes(tracks, bpm, meter, ppq)
        out_dir = safe_mkdir(Path(folder)) if folder else export_dir()
        path = safe_write_bytes(out_dir / name, data)
    except FLWriteBlocked as exc:
        return {"ok": False, "code": "FL_FILES_RESTRICTED", "message": str(exc)}
    except (ValueError, OSError) as exc:
        return {"ok": False, "code": "INVALID_VALUE", "message": str(exc)}
    n = sum(len(t.get("events", [])) for t in tracks)
    return {"ok": True, "path": str(path), "tracks": len(tracks), "notes": n, "bpm": bpm, "meter": meter,
            "next_step": "Drag this .mid from the export folder into FL Studio's Playlist or Piano roll."}


def _read_vlq(b: bytes, i: int) -> tuple[int, int]:
    v = 0
    while True:
        c = b[i]
        i += 1
        v = (v << 7) | (c & 0x7F)
        if not c & 0x80:
            return v, i


def read_midi(path_or_bytes: str | Path | bytes) -> dict[str, Any]:
    data = path_or_bytes if isinstance(path_or_bytes, bytes) else Path(path_or_bytes).read_bytes()
    if data[:4] != b"MThd":
        raise ValueError("Not a MIDI file.")
    fmt, ntr, ppq = (int.from_bytes(data[8 + 2 * i : 10 + 2 * i], "big") for i in range(3))
    pos = 8 + int.from_bytes(data[4:8], "big")
    out: dict[str, Any] = {"format": fmt, "ppq": ppq, "tracks": [], "bpm": None, "meter": None}
    for _ in range(ntr):
        assert data[pos : pos + 4] == b"MTrk"
        ln = int.from_bytes(data[pos + 4 : pos + 8], "big")
        b, i, tick, running = data[pos + 8 : pos + 8 + ln], 0, 0, 0
        pos += 8 + ln
        name, active, notes = "", {}, []
        while i < len(b):
            dt, i = _read_vlq(b, i)
            tick += dt
            st = b[i]
            if st == 0xFF:
                typ = b[i + 1]
                ml, j = _read_vlq(b, i + 2)
                meta = b[j : j + ml]
                i = j + ml
                if typ == 0x03:
                    name = meta.decode("utf-8", "replace")
                elif typ == 0x51:
                    out["bpm"] = round(60_000_000 / int.from_bytes(meta, "big"), 3)
                elif typ == 0x58:
                    out["meter"] = f"{meta[0]}/{2 ** meta[1]}"
                continue
            if st & 0x80:
                running, i = st, i + 1
            kind, ch = running & 0xF0, (running & 0x0F) + 1
            d1, d2 = b[i], b[i + 1]
            i += 2
            if kind == 0x90 and d2 > 0:
                active[(ch, d1)] = (tick, d2)
            elif kind in (0x80, 0x90):
                st_tick, vel = active.pop((ch, d1), (tick, 0))
                notes.append({"note": d1, "channel": ch, "velocity": vel, "start_beat": st_tick / ppq, "duration_beats": (tick - st_tick) / ppq})
        out["tracks"].append({"name": name, "notes": sorted(notes, key=lambda n: (n["start_beat"], n["note"]))})
    return out


# --------------------------------------------------------------------------------------- live streaming
class NoteStreamer:
    """BPM-synced Note On/Off streaming (audition). ``send_short(dword)`` is the pitcherd raw sender.

    Timing: sleep until ~2 ms before each event, then spin on a high-resolution clock. The injectable
    clock/sleep make the scheduler testable; ``log`` records (scheduled_s, actual_s) for jitter checks.
    """

    def __init__(self, send_short: Callable[[int], dict[str, Any]], bpm: float, clock: Callable[[], float] = time.perf_counter,
                 sleep: Callable[[float], None] = time.sleep, spin_s: float = 0.002) -> None:
        if not (math.isfinite(bpm) and 20 <= bpm <= 400):
            raise ValueError("BPM must be 20..400.")
        self.send = send_short
        self.bpm = bpm
        self.clock = clock
        self.sleep = sleep
        self.spin_s = spin_s
        self.log: list[tuple[float, float]] = []
        self._stop = False

    def schedule(self, events: list[NoteEvent]) -> list[tuple[float, int]]:
        q = 60.0 / self.bpm
        out: list[tuple[float, int, int]] = []
        for e in events:
            e.validate()
            if e.channel == 16:
                raise ValueError("Channel 16 is reserved for assistant control; use 1..15.")
            ch = e.channel - 1
            out.append((e.start_beat * q, 1, 0x90 | ch | (e.note << 8) | (e.velocity << 16)))
            out.append(((e.start_beat + e.duration_beats) * q, 0, 0x80 | ch | (e.note << 8)))
        out.sort(key=lambda z: (z[0], z[1]))
        return [(t, d) for t, _, d in out]

    def play(self, events: list[NoteEvent]) -> dict[str, Any]:
        plan = self.schedule(events)
        t0 = self.clock()
        errors = 0
        channels = {e.channel for e in events}
        try:
            for when, dword in plan:
                if self._stop:
                    break
                target = t0 + when
                while True:
                    remaining = target - self.clock()
                    if remaining <= 0:
                        break
                    if remaining > self.spin_s:
                        self.sleep(remaining - self.spin_s)
                r = self.send(dword)
                self.log.append((when, self.clock() - t0))
                if not r.get("ok"):
                    errors += 1
        finally:
            for ch in channels:  # All Notes Off so nothing hangs if we were interrupted
                self.send(0xB0 | (ch - 1) | (123 << 8))
        jitter = [abs(a - s) * 1000 for s, a in self.log]
        return {"ok": errors == 0, "messages": len(self.log), "errors": errors,
                "max_jitter_ms": round(max(jitter), 3) if jitter else 0.0, "stopped": self._stop}

    def stop(self) -> None:
        self._stop = True
