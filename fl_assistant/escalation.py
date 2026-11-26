"""Compact (<= 300 token) escalation packet for Claude / Antigravity.

The local zero-token router handles known commands. When it can't, it hands the AI one small JSON packet
with just enough context (utterance, live FL state, last metrics/coach result). Token use is estimated
conservatively at 3 characters per token; fields are dropped/trimmed until the packet fits.
"""

from __future__ import annotations

import json
import math
from typing import Any

TOKEN_BUDGET = 300
CHARS_PER_TOKEN = 3.0  # conservative for JSON (real tokenizers average ~3.5-4 chars/token)


def estimate_tokens(obj: Any) -> int:
    return math.ceil(len(json.dumps(obj, separators=(",", ":"), default=str)) / CHARS_PER_TOKEN)


def _round(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 1) if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items() if x is not None}
    if isinstance(v, list):
        return [_round(x) for x in v[:6]]
    return v


def build_escalation_packet(
    utterance: str,
    state: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    coach: dict[str, Any] | None = None,
    hint: str = "",
    budget: int = TOKEN_BUDGET,
) -> dict[str, Any]:
    st = state or {}
    keep_state = {k: st.get(k) for k in ("connected", "playing", "recording", "tempo", "meter", "track", "pattern", "peak_db") if k in st}
    m = metrics or {}
    keep_metrics = {k: m.get(k) for k in ("integrated_lufs", "true_peak_dbtp", "peak_dbfs", "crest_factor_db", "stereo_correlation") if k in m}
    c = coach or {}
    keep_coach: dict[str, Any] = {}
    if c.get("timing", {}).get("ok"):
        t = c["timing"]
        keep_coach["timing"] = {"offset_ms": t.get("offset_ms"), "rush": t.get("rushing_bars"), "drag": t.get("dragging_bars")}
    if c.get("pitch", {}).get("ok"):
        keep_coach["pitch_cents"] = c["pitch"].get("mean_cents")
    if c.get("plan"):
        keep_coach["fix"] = c["plan"].get("primary")
    packet: dict[str, Any] = {
        "v": 1,
        "ask": str(utterance).strip()[:400],
        "fl": _round(keep_state),
        "mix": _round(keep_metrics),
        "coach": _round(keep_coach),
        "rules": "Never write FL program files/binaries; record/undo/save need user confirm. Use fl_* MCP tools.",
        "hint": str(hint)[:160],
    }
    # shrink until it fits: drop empties, then optional sections, then truncate the ask
    packet = {k: v for k, v in packet.items() if v not in ({}, "", None)}
    for key in ("hint", "coach", "mix"):
        if estimate_tokens(packet) <= budget - 5:
            break
        packet.pop(key, None)
    while estimate_tokens(packet) > budget - 5 and len(packet["ask"]) > 40:
        packet["ask"] = packet["ask"][: max(40, int(len(packet["ask"]) * 0.75))] + "…"
    packet["tokens_est"] = estimate_tokens(packet)
    return packet
