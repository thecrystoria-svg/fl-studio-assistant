"""Live FL Studio state as reported by the controller script's SysEx v2 telemetry (thread-safe)."""

from __future__ import annotations

import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable


@dataclass
class FLState:
    connected: bool = False
    protocol: str = "none"  # none | cc_v1 | sysex_v2
    playing: bool = False
    recording: bool = False
    metronome: bool = False
    count_in: bool = False
    song_mode: bool = False
    overdub: bool = False
    loop_record: bool = False
    tempo: float = 0.0
    meter_num: int = 4
    meter_den: int = 4
    track: int = 0
    channel: int = 0
    pattern: int = 1
    peak_l: float = 0.0
    peak_r: float = 0.0
    song_pos: float = 0.0
    script_version: int = 0
    last_update: float = 0.0
    last_ack: dict[str, Any] = field(default_factory=dict)
    last_nack: dict[str, Any] = field(default_factory=dict)
    heartbeat_rtt_ms: float | None = None
    missed_heartbeats: int = 0


class StateStore:
    """Holds the latest FLState and notifies listeners on change."""

    STALE_AFTER_SEC = 6.0

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._s = FLState()
        self._lock = threading.RLock()
        self._clock = clock
        self._listeners: list[Callable[[FLState], None]] = []

    def update(self, **fields: Any) -> FLState:
        with self._lock:
            for k, v in fields.items():
                if hasattr(self._s, k):
                    setattr(self._s, k, v)
            self._s.last_update = self._clock()
            snap = FLState(**asdict(self._s))
        for fn in list(self._listeners):
            try:
                fn(snap)
            except Exception:
                pass
        return snap

    def on_change(self, fn: Callable[[FLState], None]) -> None:
        self._listeners.append(fn)

    def snapshot(self) -> FLState:
        with self._lock:
            return FLState(**asdict(self._s))

    def is_stale(self) -> bool:
        with self._lock:
            return self._s.last_update == 0.0 or self._clock() - self._s.last_update > self.STALE_AFTER_SEC

    def compact(self) -> dict[str, Any]:
        """Low-token view for MCP / escalation (no ACK payload dumps)."""
        s = self.snapshot()
        return {
            "connected": s.connected and not self.is_stale(),
            "protocol": s.protocol,
            "playing": s.playing,
            "recording": s.recording,
            "tempo": round(s.tempo, 2),
            "meter": f"{s.meter_num}/{s.meter_den}",
            "track": s.track,
            "pattern": s.pattern,
            "metronome": s.metronome,
            "count_in": s.count_in,
            "song_mode": s.song_mode,
            "peak_db": _peak_db(max(s.peak_l, s.peak_r)),
            "rtt_ms": s.heartbeat_rtt_ms,
        }


def _peak_db(lin: float) -> float | None:
    import math

    return round(20 * math.log10(lin), 1) if lin > 1e-6 else None
