"""Code-level protection for FL Studio's PROGRAM INSTALLATION (binaries), with user files left writable.

Boundary (since v0.4): the assistant may write FL user content — projects (.flp), presets (.fst/.fsc/.fnv),
templates, the Settings\\Hardware controller script, and anything else under Documents\\Image-Line\\FL Studio
or a relocated User data folder. It must never modify FL Studio's program installation
(``Program Files\\Image-Line``, ``Program Files (x86)\\Image-Line``, or a custom install folder found in the
registry) or any executable/plugin binary (.exe, .dll, .vst, .vst3, .scr).

Three layers enforce the policy:

1. ``SafeIO`` helpers (``safe_write_bytes`` / ``safe_write_text`` / ``safe_copy`` / ``safe_open_write`` /
   ``safe_temp_path`` / ``safe_unlink``) are the ONLY sanctioned way for ``fl_assistant`` code to write.
   ``tests/test_phase0_safety.py`` AST-scans the package and fails if any other module writes directly.
2. ``install_fl_audit_hook()`` registers a ``sys.addaudithook`` guard that refuses write-mode ``open``,
   rename/replace/remove/mkdir/copy/move/rmtree events whose target is protected, even if some
   future code (or a library called from Python) bypasses SafeIO.
3. Protected roots are discovered dynamically: any ``Program Files*\\...\\Image-Line`` path, default install
   folders, registry directories that actually contain the FL Studio executable (custom install location),
   ``FLA_EXTRA_PROTECTED_DIRS``, and roots registered at runtime (e.g. the read-only take watcher's folder).

Limits (documented, not hidden): the audit hook cannot see writes made by native libraries or by
subprocesses. Saving the project is FL Studio's own action, triggered only after an explicit user confirm.
"""

from __future__ import annotations

import contextlib
import os
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, Iterator

try:  # Windows only; keep the module importable everywhere (tests run on Linux too).
    import winreg  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - exercised on non-Windows hosts
    winreg = None  # type: ignore[assignment]

PROGRAM_DIR_PREFIX = "program files"  # matches "Program Files" and "Program Files (x86)"
INSTALL_VENDOR_MARKERS = ("image-line", "image line")
PROTECTED_DIR_MARKERS = ("program files\\image-line", "program files (x86)\\image-line")  # reported by get_safety_policy
PROTECTED_FL_EXTENSIONS = {".exe", ".dll", ".vst", ".vst3", ".scr"}
FL_EXECUTABLES = ("fl64.exe", "fl.exe", "fl studio.exe", "fl64 (scaled).exe")

FL_SAFETY_POLICY_TEXT = (
    "SAFETY BOUNDARY: Never modify, overwrite, rename, delete, or write inside FL Studio's program installation "
    "(Program Files\\Image-Line, Program Files (x86)\\Image-Line, or a custom FL install folder) or any executable/plugin "
    "binary (.exe, .dll, .vst, .vst3, .scr). User content IS allowed: projects (.flp), presets (.fst/.fsc/.fnv), "
    "templates and the controller script under Documents\\Image-Line\\FL Studio (or a relocated User data folder), "
    "always written through SafeIO. Record, undo and save change the project and require an explicit user confirmation."
)

_EXTRA_ENV = "FLA_EXTRA_PROTECTED_DIRS"
_lock = threading.RLock()
_extra_roots: set[str] = set()
_dynamic_roots: set[str] | None = None
_hook_installed = False
_guard = threading.local()


class FLWriteBlocked(PermissionError):
    """Raised when code tries to write into a protected FL Studio location."""


# --------------------------------------------------------------------------------------------
# Path normalisation & protected-root discovery
# --------------------------------------------------------------------------------------------


def _norm(path: str | os.PathLike[str] | bytes) -> str:
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    p = os.path.abspath(os.fspath(path))
    try:
        p = os.path.realpath(p)
    except (OSError, ValueError):
        pass
    return os.path.normcase(p).rstrip("\\/") or os.path.normcase(p)


def _is_too_broad(root: str) -> bool:
    """Refuse roots that would block ordinary writes (drive roots, home, Documents, temp, ancestors of these)."""
    norm = _norm(root)
    drive, rest = os.path.splitdrive(norm)
    parts = [p for p in rest.replace("\\", "/").split("/") if p]
    if len(parts) < 2:
        return True
    h = Path.home()
    broad_paths = [h, tempfile.gettempdir(), Path(__file__).resolve().parent.parent, sys.prefix, sys.base_prefix]
    broad_paths += [h / n for n in ("Documents", "Desktop", "Downloads", "Music", "Pictures", "Videos", "OneDrive", "AppData")]
    broad_paths += [h / "OneDrive" / "Documents", h / "AppData" / "Local", h / "AppData" / "Roaming"]
    broad_paths += [os.environ[v] for v in ("LOCALAPPDATA", "APPDATA", "ProgramFiles", "ProgramFiles(x86)", "CommonProgramFiles") if os.environ.get(v)]
    broad = {_norm(b) for b in broad_paths}
    if norm in broad:
        return True
    sep = os.sep
    return any(b.startswith(norm + sep) for b in broad)


def _iter_registry_paths() -> Iterator[str]:
    """Yield absolute directory paths stored as string values under the Image-Line registry keys.

    Heuristic: FL Studio stores its configured folders (user data, recorded audio, plugin search paths)
    as REG_SZ values; the exact value names vary by version, so every existing absolute directory is
    collected. Verify against a real FL install (registry layout not confirmed in this repo yet).
    """
    if winreg is None or os.name != "nt":
        return
    roots = [(winreg.HKEY_CURRENT_USER, r"Software\Image-Line"), (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Image-Line")]

    def walk(hive: Any, sub: str, depth: int) -> Iterator[str]:
        try:
            key = winreg.OpenKey(hive, sub)
        except OSError:
            return
        with key:
            try:
                n_sub, n_val, _ = winreg.QueryInfoKey(key)
            except OSError:
                return
            for i in range(n_val):
                try:
                    _name, val, typ = winreg.EnumValue(key, i)
                except OSError:
                    continue
                if typ in (winreg.REG_SZ, winreg.REG_EXPAND_SZ) and isinstance(val, str):
                    for cand in val.split(";"):
                        cand = os.path.expandvars(cand.strip().strip('"'))
                        if len(cand) > 3 and cand[1:3] in (":\\", ":/") and os.path.isdir(cand):
                            yield cand
            if depth > 0:
                for i in range(n_sub):
                    try:
                        child = winreg.EnumKey(key, i)
                    except OSError:
                        continue
                    yield from walk(hive, sub + "\\" + child, depth - 1)

    for hive, sub in roots:
        yield from walk(hive, sub, 4)


def _default_fl_dirs() -> list[str]:
    """Default FL Studio PROGRAM installation folders (user-data folders are intentionally not protected)."""
    cands = [
        Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Image-Line",
        Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Image-Line",
    ]
    return [str(c) for c in cands if c.exists()]


def _looks_like_install(path: str) -> bool:
    """True only for a folder that contains the FL Studio executable (a custom installation location)."""
    try:
        names = {n.lower() for n in os.listdir(path)}
    except OSError:
        return False
    return any(exe in names for exe in FL_EXECUTABLES)


def discover_protected_roots(refresh: bool = False) -> list[str]:
    """Return normalised protected directory roots (dynamic registry + defaults + env + registered)."""
    global _dynamic_roots
    with _lock:
        if _dynamic_roots is None or refresh:
            found: set[str] = set()
            install_dirs = [p for p in _iter_registry_paths() if _looks_like_install(p)]
            for cand in list(_default_fl_dirs()) + install_dirs:
                if not _is_too_broad(cand):
                    found.add(_norm(cand))
            _dynamic_roots = found
        env = {_norm(p) for p in os.environ.get(_EXTRA_ENV, "").split(os.pathsep) if p.strip()}
        return sorted(_dynamic_roots | _extra_roots | {e for e in env if not _is_too_broad(e)})


def register_protected_root(path: str | os.PathLike[str]) -> dict[str, Any]:
    """Add a protected root at runtime (e.g. a relocated FL User data folder the user points to)."""
    if _is_too_broad(os.fspath(path)):
        return {"ok": False, "code": "ROOT_TOO_BROAD", "message": f"Refusing to protect overly broad path {path}."}
    with _lock:
        _extra_roots.add(_norm(path))
    return {"ok": True, "root": _norm(path)}


def is_protected_path(target: str | os.PathLike[str] | bytes) -> tuple[bool, str]:
    """Return (protected, reason) for a filesystem path."""
    norm = _norm(target)
    lowered = norm.lower()
    parts = [p for p in lowered.replace("\\", "/").split("/") if p]
    for i, part in enumerate(parts):
        if part.startswith(PROGRAM_DIR_PREFIX) and any(m in later for later in parts[i + 1 :] for m in INSTALL_VENDOR_MARKERS):
            return True, "FL Studio program installation folder"
    if os.path.splitext(lowered)[1] in PROTECTED_FL_EXTENSIONS:
        return True, f"protected FL/plugin file type '{os.path.splitext(lowered)[1]}'"
    sep = os.sep
    for root in discover_protected_roots():
        if norm == root or norm.startswith(root + sep):
            return True, f"inside protected FL folder {root}"
    return False, ""


def check_fl_write_allowed(target: str | Path) -> dict[str, Any]:
    """Verify a write path does not touch any FL Studio directory or protected FL file type."""
    protected, reason = is_protected_path(target)
    resolved = _norm(target)
    if protected:
        return {
            "ok": False,
            "code": "FL_FILES_RESTRICTED",
            "path": resolved,
            "message": f"Blocked by safety policy: writing to {reason} is strictly prohibited.",
        }
    return {"ok": True, "path": resolved}


def _require_allowed(target: str | os.PathLike[str]) -> Path:
    guard = check_fl_write_allowed(target)
    if not guard["ok"]:
        raise FLWriteBlocked(guard["message"])
    return Path(target)


# --------------------------------------------------------------------------------------------
# SafeIO — the only sanctioned writers in fl_assistant
# --------------------------------------------------------------------------------------------


def safe_mkdir(path: str | os.PathLike[str]) -> Path:
    p = _require_allowed(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def safe_write_bytes(path: str | os.PathLike[str], data: bytes) -> Path:
    p = _require_allowed(path)
    with open(p, "wb") as fh:
        fh.write(data)
    return p


def safe_write_text(path: str | os.PathLike[str], text: str, encoding: str = "utf-8") -> Path:
    return safe_write_bytes(path, text.encode(encoding))


@contextlib.contextmanager
def safe_open_write(path: str | os.PathLike[str]) -> Iterator[Any]:
    """Open a binary file for writing after the safety check (for chunked writes)."""
    p = _require_allowed(path)
    with open(p, "wb") as fh:
        yield fh


def safe_copy(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> Path:
    """Copy file contents + metadata; reading the source is fine, only the destination is checked."""
    import shutil

    d = _require_allowed(dst)
    shutil.copy2(src, d)
    return d


def safe_unlink(path: str | os.PathLike[str]) -> None:
    p = _require_allowed(path)
    p.unlink(missing_ok=True)


@contextlib.contextmanager
def safe_temp_path(suffix: str = "") -> Iterator[Path]:
    """Yield a fresh empty temp-file path in the OS temp dir and always delete it afterwards."""
    fd, name = tempfile.mkstemp(suffix=suffix, prefix="fla_")
    os.close(fd)
    path = _require_allowed(name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def app_data_dir(sub: str | None = None) -> Path:
    """Sanctioned cache/data folder: %LOCALAPPDATA%\\FLAssistant (override with FLA_DATA_DIR). Created via SafeIO."""
    env = os.environ.get("FLA_DATA_DIR")
    if env:
        base = Path(env)
    elif os.environ.get("LOCALAPPDATA"):
        base = Path(os.environ["LOCALAPPDATA"]) / "FLAssistant"
    else:
        base = Path.home() / ".local" / "share" / "FLAssistant"
    return safe_mkdir(base / sub if sub else base)


def export_dir() -> Path:
    """Default folder for generated .mid files (override with FLA_EXPORT_DIR; must not be an FL folder)."""
    env = os.environ.get("FLA_EXPORT_DIR")
    return safe_mkdir(Path(env)) if env else app_data_dir("exports")


def safe_write_json(path: str | os.PathLike[str], obj: Any) -> Path:
    import json

    return safe_write_text(path, json.dumps(obj, indent=2, default=str))


# --------------------------------------------------------------------------------------------
# Runtime audit hook
# --------------------------------------------------------------------------------------------

_WRITE_FLAGS = 0
for _flag in ("O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND"):
    _WRITE_FLAGS |= getattr(os, _flag, 0)

# event -> indexes of path arguments that are written/destroyed
_PATH_EVENTS: dict[str, tuple[int, ...]] = {
    "os.remove": (0,),
    "os.rmdir": (0,),
    "os.mkdir": (0,),
    "os.rename": (0, 1),
    "os.replace": (0, 1),  # not a distinct CPython event today; kept for forward compatibility
    "os.truncate": (0,),
    "os.chmod": (0,),
    "os.utime": (0,),
    "os.symlink": (1,),
    "os.link": (1,),
    "os.chown": (0,),
    "shutil.copyfile": (1,),
    "shutil.copymode": (1,),
    "shutil.copystat": (1,),
    "shutil.copytree": (1,),
    "shutil.move": (0, 1),
    "shutil.rmtree": (0,),
    "shutil.chown": (0,),
}


def _is_write_open(mode: Any, flags: Any) -> bool:
    if isinstance(mode, str) and any(ch in mode for ch in "wax+"):
        return True
    return isinstance(flags, int) and bool(flags & _WRITE_FLAGS)


def _audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if event != "open" and event not in _PATH_EVENTS:
        return
    if getattr(_guard, "busy", False):
        return
    _guard.busy = True
    try:
        if event == "open":
            if len(args) < 3 or not _is_write_open(args[1], args[2]):
                return
            targets = (args[0],)
        else:
            targets = tuple(args[i] for i in _PATH_EVENTS[event] if i < len(args))
        for t in targets:
            if t is None or isinstance(t, int):
                continue
            try:
                protected, reason = is_protected_path(t)
            except Exception:  # never crash unrelated code because of a path we cannot parse
                continue
            if protected:
                raise FLWriteBlocked(f"Blocked by FL safety audit hook ({event}): {reason}: {os.fsdecode(t) if isinstance(t, bytes) else t}")
    finally:
        _guard.busy = False


def install_fl_audit_hook() -> bool:
    """Install the process-wide audit hook once. Audit hooks cannot be removed (by design)."""
    global _hook_installed
    with _lock:
        if _hook_installed:
            return False
        discover_protected_roots()
        sys.addaudithook(_audit_hook)
        _hook_installed = True
        return True


def audit_hook_installed() -> bool:
    return _hook_installed


def get_safety_policy() -> dict[str, Any]:
    """Return active FL Studio non-modification restriction details."""
    return {
        "ok": True,
        "read_only_on_fl_files": False,
        "read_only_on_fl_install": True,
        "audit_hook_active": _hook_installed,
        "protected_dir_markers": list(PROTECTED_DIR_MARKERS),
        "protected_extensions": sorted(PROTECTED_FL_EXTENSIONS),
        "protected_roots": discover_protected_roots(),
        "writable_user_content": [".flp", ".fst", ".fsc", ".fnv", ".flm", "Documents\\Image-Line\\FL Studio (incl. Settings\\Hardware, Templates, Presets)"],
        "save_command": "allowed only after explicit user confirmation (like record and undo)",
        "policy": FL_SAFETY_POLICY_TEXT,
    }
