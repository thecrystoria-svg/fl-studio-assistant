"""Bounded, hysteresis-protected mix auto-tweaks (self-healing).

Rules (all enforced here, independent of who calls it):
* finite inputs only (NaN/Inf metrics are ignored, never acted on),
* at most ``max_step_db`` (1 dB) per change and ``max_total_db`` (6 dB) cumulative,
* at least ``cooldown_s`` (2 s) between changes,
* a dead-band around the target so it never oscillates (hysteresis),
* reduce-only by default: it lowers a hot level; it never pushes gain up on its own.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable


class MixAutoTweaker:
    def __init__(
        self,
        apply_fn: Callable[[float], dict[str, Any]],
        target_db: float = -1.0,
        deadband_db: float = 0.5,
        max_step_db: float = 1.0,
        cooldown_s: float = 2.0,
        max_total_db: float = 6.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not (0 < max_step_db <= 1.0) or cooldown_s < 2.0:
            raise ValueError("Safety bounds: max_step_db must be in (0, 1] and cooldown_s >= 2.")
        self.apply_fn = apply_fn
        self.target = target_db
        self.deadband = deadband_db
        self.max_step = max_step_db
        self.cooldown = cooldown_s
        self.max_total = max_total_db
        self.clock = clock
        self.total = 0.0
        self.last_change = -math.inf
        self.history: list[dict[str, Any]] = []

    def observe(self, measured_db: float) -> dict[str, Any]:
        """Feed a level (e.g. master true peak in dBTP). Returns what (if anything) was changed."""
        now = self.clock()
        if not isinstance(measured_db, (int, float)) or not math.isfinite(measured_db):
            return {"changed": False, "reason": "non-finite measurement ignored"}
        excess = measured_db - self.target
        if excess <= self.deadband:
            return {"changed": False, "reason": "within dead-band"}
        if now - self.last_change < self.cooldown:
            return {"changed": False, "reason": "cooldown"}
        room = self.max_total - abs(self.total)
        if room <= 1e-9:
            return {"changed": False, "reason": "cumulative limit reached; ask the user"}
        step = -min(self.max_step, excess, room)
        res = self.apply_fn(step)
        if not res.get("ok"):
            return {"changed": False, "reason": f"apply failed: {res.get('code')}"}
        self.total += step
        self.last_change = now
        rec = {"changed": True, "step_db": round(step, 3), "total_db": round(self.total, 3), "at": now}
        self.history.append(rec)
        return rec
