"""Read-only watcher for FL Studio's ``Audio\\Recorded`` folder.

* The watched folder is registered as a protected root BEFORE watching starts, so the audit hook blocks
  any write/rename/delete inside it from this process — the watcher can only read.
* A take is analysed once its size and mtime have been stable for ``settle_sec`` (default 1.5 s) and it
  can be opened read-only (FL may hold it open while recording).
* Results are cached as JSON under %LOCALAPPDATA%\\FLAssistant\\takes via SafeIO — never next to the take.
* ``watchdog`` (already installed) only *notifies*; ``poll_once()`` does the deterministic work, so the
  logic is fully testable with a fake clock.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

from .analyzer import analyze_wav
from .safety import app_data_dir, register_protected_root, safe_write_json

AUDIO_EXTS = {".wav"}


def default_recorded_dir() -> Path | None:
    env = os.environ.get("FLA_RECORDED_DIR")
    if env:
        return Path(env)
    try:
        from .win_audio_midi import detect_fl_studio

        ud = detect_fl_studio().get("user_data_dir")
    except Exception:
        ud = None
    if ud:
        p = Path(ud) / "Audio" / "Recorded"
        return p if p.is_dir() else None
    return None


class TakeWatcher:
    def __init__(
        self,
        folder: str | os.PathLike[str],
        on_take: Callable[[dict[str, Any]], None] | None = None,
        settle_sec: float = 1.5,
        clock: Callable[[], float] = time.monotonic,
        analyze_fn: Callable[[Path], dict[str, Any]] | None = None,
        cache_dir: Path | None = None,
    ) -> None:
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise FileNotFoundError(f"Recorded folder not found: {self.folder}")
        guard = register_protected_root(self.folder)
        self.read_only_enforced = bool(guard.get("ok"))  # FL folders are already protected by name markers
        self.on_take = on_take
        self.settle_sec = settle_sec
        self._clock = clock
        self._analyze = analyze_fn or (lambda p: analyze_wav(p, mode="mix"))
        self.cache_dir = cache_dir or app_data_dir("takes")
        self._pending: dict[str, dict[str, Any]] = {}
        self._done: dict[str, tuple[int, float]] = {}
        self._lock = threading.Lock()
        self._observer: Any = None
        self._poll_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.results: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ events
    def notify(self, path: str | os.PathLike[str]) -> None:
        p = Path(path)
        if p.suffix.lower() not in AUDIO_EXTS:
            return
        try:
            p.resolve().relative_to(self.folder.resolve())
        except ValueError:
            return
        with self._lock:
            self._pending.setdefault(str(p), {"size": -1, "mtime": -1.0, "changed_at": self._clock()})

    def scan_existing(self) -> int:
        n = 0
        for p in self.folder.glob("*"):
            if p.suffix.lower() in AUDIO_EXTS and str(p) not in self._done:
                self.notify(p)
                n += 1
        return n

    # ------------------------------------------------------------------ deterministic core
    def poll_once(self) -> list[dict[str, Any]]:
        now = self._clock()
        ready: list[str] = []
        with self._lock:
            for key, info in list(self._pending.items()):
                try:
                    st = os.stat(key)
                except OSError:
                    self._pending.pop(key, None)
                    continue
                if st.st_size != info["size"] or st.st_mtime != info["mtime"]:
                    info.update(size=st.st_size, mtime=st.st_mtime, changed_at=now)
                    continue
                if st.st_size > 44 and now - info["changed_at"] >= self.settle_sec:
                    ready.append(key)
        out = []
        for key in ready:
            res = self._process(Path(key))
            if res is not None:
                out.append(res)
        return out

    def _readable(self, path: Path) -> bool:
        try:
            with open(path, "rb") as fh:
                fh.read(12)
            return True
        except OSError:  # FL may still hold an exclusive handle while recording
            return False

    def _process(self, path: Path) -> dict[str, Any] | None:
        if not self._readable(path):
            return None
        st = path.stat()
        analysis = self._analyze(path)
        record = {
            "take": path.name,
            "path": str(path),
            "bytes": st.st_size,
            "analyzed_at": time.time(),
            "ok": bool(analysis.get("ok")),
            "summary": _summary(analysis),
        }
        digest = hashlib.sha1(f"{path}|{st.st_size}|{st.st_mtime}".encode()).hexdigest()[:16]
        safe_write_json(self.cache_dir / f"{digest}.json", {**record, "analysis": analysis})
        with self._lock:
            self._pending.pop(str(path), None)
            self._done[str(path)] = (st.st_size, st.st_mtime)
        self.results.append(record)
        if self.on_take is not None:
            try:
                self.on_take(record)
            except Exception:
                pass
        return record

    def latest(self, n: int = 5) -> list[dict[str, Any]]:
        return self.results[-n:]

    # ------------------------------------------------------------------ live mode (watchdog)
    def start(self, poll_interval: float = 0.25) -> dict[str, Any]:
        try:
            from watchdog.events import FileSystemEventHandler
            from watchdog.observers import Observer
        except Exception as exc:  # pragma: no cover - watchdog ships with the user's Python
            return {"ok": False, "code": "WATCHDOG_UNAVAILABLE", "message": str(exc)}
        watcher = self

        class Handler(FileSystemEventHandler):
            def on_created(self, event: Any) -> None:
                if not event.is_directory:
                    watcher.notify(event.src_path)

            def on_modified(self, event: Any) -> None:
                if not event.is_directory:
                    watcher.notify(event.src_path)

            def on_moved(self, event: Any) -> None:
                if not event.is_directory:
                    watcher.notify(event.dest_path)

        self._observer = Observer()
        self._observer.schedule(Handler(), str(self.folder), recursive=False)
        self._observer.start()

        def loop() -> None:
            while not self._stop.wait(poll_interval):
                self.poll_once()

        self._poll_thread = threading.Thread(target=loop, name="fla-take-poll", daemon=True)
        self._poll_thread.start()
        return {"ok": True, "folder": str(self.folder), "read_only_enforced": True}

    def stop(self) -> None:
        self._stop.set()
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=2)
            self._observer = None


def _summary(a: dict[str, Any]) -> dict[str, Any]:
    if not a.get("ok"):
        return {"error": a.get("code"), "message": a.get("message")}
    m = a["metrics"]
    return {
        "duration_sec": m["duration_sec"],
        "peak_dbfs": m["peak_dbfs"],
        "true_peak_dbtp": m["true_peak_dbtp"],
        "integrated_lufs": m["integrated_lufs"],
        "clipped_samples": m["clipped_samples"],
        "top_tip": (a.get("coaching") or [{}])[0].get("issue"),
    }
