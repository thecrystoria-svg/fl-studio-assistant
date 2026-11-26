"""Named stock-plugin parameter maps, discovery cache, and display-string calibration.

How a semantic command like "cut 300 Hz mud -3 dB on EQ2 band 2" becomes a parameter value:
1. ``discover()`` asks the FL script for the plugin name and every parameter name (SysEx PLUGIN_DUMP) and
   caches the dump as JSON under %LOCALAPPDATA%\\FLAssistant\\plugins (SafeIO).
2. ``resolve_param()`` finds the parameter by regex on the REAL names from the dump (never a hard-coded
   index), after verifying the slot holds the expected plugin.
3. ``calibrate()`` binary-searches the normalised value whose FL display string (getParamValueString via
   SysEx PARAM_PROBE) equals the target ("300 Hz", "-3.0 dB"). Probing restores the original value.
4. If the FL version lacks getParamValueString, an approximate fallback curve is used and the result is
   flagged ``approximate: true``. Fallback ranges are best-effort and marked unverified.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .safety import app_data_dir, safe_write_json

# --------------------------------------------------------------------------------------- display parsing
_NUM = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))"


def parse_display(text: str) -> float | None:
    """Parse FL parameter display strings into a number in the parameter's natural unit.

    Hz/kHz -> Hz, dB -> dB (-inf -> -inf), ms/s -> ms, % -> percent, On/Off -> 1/0, Merged/Mono -> -100 (%).
    """
    t = str(text).strip().lower().replace(",", ".")
    if not t:
        return None
    if t in {"on", "yes", "enabled"}:
        return 1.0
    if t in {"off", "no", "disabled"}:
        return 0.0
    if "inf" in t and "db" in t:
        return -math.inf if "-" in t else math.inf
    if t in {"merged", "mono"}:
        return -100.0
    m = re.search(_NUM + r"\s*(khz|hz|db|ms|s|sec|%|percent|x|st|semitones|ct|cents)?", t)
    if not m:
        return None
    val, unit = float(m.group(1)), (m.group(2) or "")
    if unit == "khz":
        return val * 1000.0
    if unit in {"s", "sec"}:
        return val * 1000.0
    return val


# --------------------------------------------------------------------------------------- fallback curves
@dataclass(frozen=True)
class Curve:
    kind: str  # "lin" | "log"
    lo: float
    hi: float

    def to_norm(self, value: float) -> float:
        if self.kind == "log":
            v = min(max(value, self.lo), self.hi)
            return math.log(v / self.lo) / math.log(self.hi / self.lo)
        return (min(max(value, self.lo), self.hi) - self.lo) / (self.hi - self.lo)

    def to_value(self, norm: float) -> float:
        n = min(max(norm, 0.0), 1.0)
        if self.kind == "log":
            return self.lo * (self.hi / self.lo) ** n
        return self.lo + n * (self.hi - self.lo)


@dataclass(frozen=True)
class ParamSpec:
    key: str
    pattern: str  # regex matched against the real parameter name (case-insensitive)
    unit: str
    fallback: Curve | None
    note: str = ""


def _eq_band_specs(n: int) -> list[ParamSpec]:
    return [
        ParamSpec(f"band{n}_freq", rf"\bband\s*{n}\b.*\bfreq", "Hz", Curve("log", 20.0, 20000.0)),
        ParamSpec(f"band{n}_gain", rf"\bband\s*{n}\b.*\b(level|gain)", "dB", Curve("lin", -18.0, 18.0)),
        ParamSpec(f"band{n}_width", rf"\bband\s*{n}\b.*\b(width|bw|q)\b", "", None),
    ]


PLUGIN_MAPS: dict[str, dict[str, Any]] = {
    "Fruity Parametric EQ 2": {
        "match": r"parametric\s*eq\s*2",
        "params": [s for n in range(1, 8) for s in _eq_band_specs(n)] + [ParamSpec("main_level", r"main\s*level|^level$|output", "dB", Curve("lin", -18.0, 18.0))],
    },
    "Fruity Limiter": {
        "match": r"fruity\s*limiter",
        "params": [
            ParamSpec("gain", r"^(limiter\s*)?gain$|input\s*gain|^gain", "dB", Curve("lin", -24.0, 24.0)),
            ParamSpec("ceiling", r"ceil", "dB", Curve("lin", -24.0, 0.0)),
            ParamSpec("release", r"rel", "ms", Curve("log", 1.0, 1000.0)),
        ],
    },
    "Maximus": {
        "match": r"maximus",
        "params": [
            ParamSpec("low_stereo_separation", r"low.*(sep|stereo|width)|(sep|stereo|width).*low", "%", Curve("lin", -100.0, 100.0),
                      "Negative = merged (mono). Calibrate: direction differs between FL versions."),
            ParamSpec("master_ceiling", r"master.*ceil|ceil.*master|^ceil", "dB", Curve("lin", -24.0, 0.0)),
            ParamSpec("master_gain", r"master.*(pre|gain)|^pre", "dB", Curve("lin", -24.0, 24.0)),
        ],
    },
    "Fruity Reeverb 2": {
        "match": r"reeverb\s*2",
        "params": [
            ParamSpec("predelay", r"pre[\s-]?del", "ms", Curve("lin", 0.0, 500.0)),
            ParamSpec("decay", r"decay|time", "ms", Curve("log", 100.0, 20000.0)),
            ParamSpec("wet", r"\bwet\b|reverb\s*level|\bmix\b", "%", Curve("lin", 0.0, 100.0)),
            ParamSpec("dry", r"\bdry\b", "%", Curve("lin", 0.0, 100.0)),
        ],
    },
    "WaveShaper": {
        "match": r"wave\s*shaper",
        "params": [
            ParamSpec("mix", r"\bmix\b|\bwet\b", "%", Curve("lin", 0.0, 100.0)),
            ParamSpec("pre_gain", r"pre", "dB", Curve("lin", -24.0, 24.0)),
            ParamSpec("post_gain", r"post", "dB", Curve("lin", -24.0, 24.0)),
        ],
    },
}
FALLBACK_NOTE = "Fallback ranges are approximate and unverified; enable display-string calibration (FL with getParamValueString) for exact values."


def canonical_plugin(name: str) -> str | None:
    low = str(name).lower()
    for canon, spec in PLUGIN_MAPS.items():
        if re.search(spec["match"], low):
            return canon
    return None


def find_spec(plugin: str, key: str) -> ParamSpec | None:
    for spec in PLUGIN_MAPS.get(plugin, {}).get("params", []):
        if spec.key == key:
            return spec
    return None


def resolve_param(dump: dict[str, Any], plugin: str, key: str) -> dict[str, Any]:
    """Verify the slot holds ``plugin`` and find ``key`` among the dumped parameter names."""
    actual = canonical_plugin(dump.get("plugin", ""))
    if actual != plugin:
        return {"ok": False, "code": "WRONG_PLUGIN", "message": f"Slot holds '{dump.get('plugin') or 'nothing'}', expected {plugin}. Load {plugin} there first."}
    spec = find_spec(plugin, key)
    if spec is None:
        return {"ok": False, "code": "UNKNOWN_PARAM", "message": f"No semantic parameter '{key}' for {plugin}.",
                "available": [p.key for p in PLUGIN_MAPS[plugin]["params"]]}
    rx = re.compile(spec.pattern, re.I)
    for p in dump.get("params", []):
        if rx.search(str(p.get("name", ""))):
            return {"ok": True, "param": int(p["index"]), "name": p["name"], "spec": spec}
    return {"ok": False, "code": "PARAM_NOT_FOUND", "message": f"No parameter matching /{spec.pattern}/ in {plugin} dump.",
            "names": [p.get("name") for p in dump.get("params", [])][:40]}


# --------------------------------------------------------------------------------------- calibration
def calibrate(probe: Callable[[float], str], target: float, iterations: int = 16, tol: float | None = None) -> dict[str, Any]:
    """Binary-search the normalised value whose display string parses to ``target``.

    ``probe(norm) -> display string``. Monotonic direction is detected from the endpoints, so inverted
    parameters work. Returns the best norm, the achieved display/value, and the absolute error.
    """
    if not math.isfinite(target):
        return {"ok": False, "code": "INVALID_VALUE", "message": "Target must be finite."}
    lo_v, hi_v = parse_display(probe(0.0)), parse_display(probe(1.0))
    if lo_v is None or hi_v is None:
        return {"ok": False, "code": "UNPARSEABLE_DISPLAY", "message": "FL display strings could not be parsed."}
    rising = hi_v >= lo_v
    vmin, vmax = (lo_v, hi_v) if rising else (hi_v, lo_v)
    clamped = min(max(target, vmin), vmax)
    lo, hi = 0.0, 1.0
    best = (abs((lo_v if math.isfinite(lo_v) else 1e9) - clamped), 0.0, str(probe(0.0)), lo_v)
    for _ in range(iterations):
        mid = (lo + hi) / 2
        text = probe(mid)
        v = parse_display(text)
        if v is None:
            break
        err = abs(v - clamped) if math.isfinite(v) else 1e9
        if err < best[0]:
            best = (err, mid, text, v)
        if tol is not None and err <= tol:
            break
        if (v < clamped) == rising:
            lo = mid
        else:
            hi = mid
    err, norm, text, value = best
    return {"ok": True, "norm": round(norm, 6), "display": text, "value": value, "error": round(err, 4),
            "clamped": clamped != target, "range": [vmin, vmax]}


def approximate_norm(spec: ParamSpec, value: float) -> dict[str, Any]:
    if spec.fallback is None:
        return {"ok": False, "code": "NO_FALLBACK", "message": f"{spec.key} needs display-string calibration on this FL version."}
    return {"ok": True, "norm": round(spec.fallback.to_norm(value), 6), "value": spec.fallback.to_value(spec.fallback.to_norm(value)),
            "approximate": True, "note": FALLBACK_NOTE}


# --------------------------------------------------------------------------------------- cache
class PluginCache:
    """JSON cache of plugin dumps and calibration points under %LOCALAPPDATA%\\FLAssistant\\plugins."""

    def __init__(self, folder: Path | None = None) -> None:
        self.folder = folder or app_data_dir("plugins")

    def _path(self, plugin: str) -> Path:
        slug = re.sub(r"[^a-z0-9]+", "_", plugin.lower()).strip("_") or "unknown"
        return self.folder / f"{slug}.json"

    def load(self, plugin: str) -> dict[str, Any] | None:
        p = self._path(plugin)
        if not p.exists():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def save(self, plugin: str, data: dict[str, Any]) -> Path:
        return safe_write_json(self._path(plugin), data)


# --------------------------------------------------------------------------------------- semantic controller
class SemanticPluginController:
    """High-level 'set <plugin>.<param> to <value in natural units>' on top of a pitcherd-like daemon."""

    def __init__(self, daemon: Any, cache: PluginCache | None = None) -> None:
        self.daemon = daemon
        self.cache = cache or PluginCache()

    def discover(self, target: str, index: int, slot: int) -> dict[str, Any]:
        dump = self.daemon.plugin_dump(target, index, slot)
        if not dump.get("ok"):
            return dump
        canon = canonical_plugin(dump.get("plugin", ""))
        if canon:
            cached = self.cache.load(canon) or {}
            cached.update(plugin=canon, raw_name=dump["plugin"], params=dump["params"], param_count=dump["param_count"])
            self.cache.save(canon, cached)
        return {"ok": True, "plugin": dump.get("plugin"), "known_as": canon, "param_count": dump.get("param_count"),
                "semantic_keys": [p.key for p in PLUGIN_MAPS[canon]["params"]] if canon else []}

    def set(self, target: str, index: int, slot: int, plugin: str, key: str, value: float, allow_approximate: bool = True) -> dict[str, Any]:
        if not (isinstance(value, (int, float)) and math.isfinite(value)):
            return {"ok": False, "code": "INVALID_VALUE", "message": "Value must be a finite number."}
        canon = canonical_plugin(plugin) or plugin
        if canon not in PLUGIN_MAPS:
            return {"ok": False, "code": "UNKNOWN_PLUGIN", "message": f"Supported: {', '.join(PLUGIN_MAPS)}"}
        dump = self.daemon.plugin_dump(target, index, slot)  # always re-verify the slot before writing
        if not dump.get("ok"):
            return dump
        res = resolve_param(dump, canon, key)
        if not res["ok"]:
            return res
        spec: ParamSpec = res["spec"]

        def probe(n: float) -> str:
            r = self.daemon.probe_param(target, index, slot, res["param"], n)
            if not r.get("ok"):
                raise RuntimeError(r.get("code", "PROBE_FAILED"))
            return str(r["display"])

        try:
            cal = calibrate(probe, float(value), tol=_tolerance(spec.unit))
        except RuntimeError as exc:
            cal = {"ok": False, "code": str(exc)}
        if not cal.get("ok"):
            if not allow_approximate:
                return cal
            cal = approximate_norm(spec, float(value))
            if not cal.get("ok"):
                return cal
        sent = self.daemon.set_param_exact(target, index, slot, res["param"], cal["norm"])
        if not sent.get("ok"):
            return sent
        return {"ok": True, "plugin": canon, "param": key, "param_index": res["param"], "param_name": res["name"],
                "requested": value, "unit": spec.unit, "norm": cal["norm"], "display": cal.get("display"),
                "approximate": bool(cal.get("approximate")), **({"note": spec.note} if spec.note else {})}

    # convenience wrappers ------------------------------------------------------------------
    def eq_band(self, track: int, slot: int, band: int, freq_hz: float | None = None, gain_db: float | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {"ok": True, "steps": []}
        for key, val in ((f"band{band}_freq", freq_hz), (f"band{band}_gain", gain_db)):
            if val is None:
                continue
            r = self.set("mixer", track, slot, "Fruity Parametric EQ 2", key, val)
            out["steps"].append(r)
            if not r.get("ok"):
                out.update(ok=False, code=r.get("code"), message=r.get("message"))
                break
        return out

    def maximus_low_mono(self, track: int, slot: int, on: bool = True) -> dict[str, Any]:
        return self.set("mixer", track, slot, "Maximus", "low_stereo_separation", -100.0 if on else 0.0)

    def limiter_ceiling(self, track: int, slot: int, ceiling_db: float) -> dict[str, Any]:
        return self.set("mixer", track, slot, "Fruity Limiter", "ceiling", ceiling_db)

    def reeverb_predelay(self, track: int, slot: int, ms: float) -> dict[str, Any]:
        return self.set("mixer", track, slot, "Fruity Reeverb 2", "predelay", ms)


def _tolerance(unit: str) -> float:
    return {"Hz": 0.5, "dB": 0.05, "ms": 0.5, "%": 0.5}.get(unit, 0.01)


def map_summary() -> list[dict[str, Any]]:
    return [{"plugin": k, "params": [p.key for p in v["params"]]} for k, v in PLUGIN_MAPS.items()]
