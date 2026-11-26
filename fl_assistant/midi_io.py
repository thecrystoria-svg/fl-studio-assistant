"""Persistent Windows MIDI ports via winmm.dll (ctypes): MidiOutPort (short + SysEx) and MidiInPort (SysEx in).

Design rules from the winmm docs:
* The MidiInProc callback runs on a driver thread and must not call other MIDI functions, so it only
  enqueues (msg, param1, param2). A worker thread copies SysEx bytes and re-queues the buffer.
* Teardown order: set closing -> midiInStop -> midiInReset (driver returns every queued buffer with
  dwBytesRecorded possibly 0; the worker must NOT re-add them) -> midiInUnprepareHeader (each) ->
  midiInClose -> stop worker. Same idea for SysEx out: prepare -> midiOutLongMsg -> wait MHDR_DONE -> unprepare.
* All winmm access goes through an injectable ``winmm`` object so tests can use a fake driver.
"""

from __future__ import annotations

import ctypes
import os
import queue
import threading
import time
from typing import Any, Callable

CALLBACK_NULL = 0x00000000
CALLBACK_FUNCTION = 0x00030000
MMSYSERR_NOERROR = 0
MIDIERR_STILLPLAYING = 65
MIM_OPEN, MIM_CLOSE, MIM_DATA, MIM_LONGDATA, MIM_ERROR, MIM_LONGERROR = 0x3C1, 0x3C2, 0x3C3, 0x3C4, 0x3C5, 0x3C6
MHDR_DONE = 0x00000001

DWORD = ctypes.c_uint32  # fixed width: matches Windows DWORD on every host (keeps tests meaningful)


class MIDIHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_void_p),
        ("dwBufferLength", DWORD),
        ("dwBytesRecorded", DWORD),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", DWORD),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
        ("dwOffset", DWORD),
        ("dwReserved", ctypes.c_size_t * 8),
    ]


_FUNCTYPE = getattr(ctypes, "WINFUNCTYPE", ctypes.CFUNCTYPE)
MidiInProc = _FUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t)


def default_winmm() -> Any:
    if os.name != "nt":
        return None
    return ctypes.windll.winmm  # type: ignore[attr-defined]


def _err(code: str, message: str) -> dict[str, Any]:
    return {"ok": False, "code": code, "message": message}


class MidiOutPort:
    """One persistent midiOut handle (opened once, reused for every message)."""

    def __init__(self, port_id: int, winmm: Any = None, done_timeout: float = 0.5) -> None:
        self.port_id = port_id
        self._winmm = winmm if winmm is not None else default_winmm()
        self._handle = ctypes.c_void_p()
        self._open = False
        self._lock = threading.Lock()
        self.done_timeout = done_timeout

    @property
    def is_open(self) -> bool:
        return self._open

    def open(self) -> dict[str, Any]:
        if self._winmm is None:
            return _err("UNSUPPORTED_OS", "Windows winmm.dll is required for MIDI.")
        with self._lock:
            if self._open:
                return {"ok": True}
            rc = self._winmm.midiOutOpen(ctypes.byref(self._handle), self.port_id, 0, 0, CALLBACK_NULL)
            if rc != MMSYSERR_NOERROR:
                return _err("MIDI_OPEN_FAILED", f"midiOutOpen({self.port_id}) failed with winmm error {rc}.")
            self._open = True
            return {"ok": True}

    def send_short(self, dword: int) -> dict[str, Any]:
        if not (isinstance(dword, int) and 0 <= dword <= 0xFFFFFF):
            return _err("INVALID_MESSAGE", "Short MIDI message must fit in 3 bytes.")
        with self._lock:
            if not self._open:
                return _err("MIDI_NOT_OPEN", "MIDI output is not open.")
            rc = self._winmm.midiOutShortMsg(self._handle, dword)
        if rc != MMSYSERR_NOERROR:
            return _err("MIDI_SEND_FAILED", f"midiOutShortMsg failed with winmm error {rc}.")
        return {"ok": True}

    def send_sysex(self, data: bytes) -> dict[str, Any]:
        data = bytes(data)
        if not data or data[0] != 0xF0 or data[-1] != 0xF7:
            return _err("INVALID_SYSEX", "SysEx must start with F0 and end with F7.")
        buf = ctypes.create_string_buffer(data, len(data))
        hdr = MIDIHDR(lpData=ctypes.addressof(buf), dwBufferLength=len(data), dwBytesRecorded=len(data))
        size = ctypes.sizeof(hdr)
        with self._lock:
            if not self._open:
                return _err("MIDI_NOT_OPEN", "MIDI output is not open.")
            if self._winmm.midiOutPrepareHeader(self._handle, ctypes.byref(hdr), size) != MMSYSERR_NOERROR:
                return _err("MIDI_SEND_FAILED", "midiOutPrepareHeader failed.")
            try:
                rc = self._winmm.midiOutLongMsg(self._handle, ctypes.byref(hdr), size)
                if rc != MMSYSERR_NOERROR:
                    return _err("MIDI_SEND_FAILED", f"midiOutLongMsg failed with winmm error {rc}.")
                deadline = time.monotonic() + self.done_timeout
                while not (hdr.dwFlags & MHDR_DONE) and time.monotonic() < deadline:
                    time.sleep(0.0005)
            finally:
                # Unprepare only once the driver is done (MIDIERR_STILLPLAYING otherwise); reset as last resort.
                if not (hdr.dwFlags & MHDR_DONE):
                    self._winmm.midiOutReset(self._handle)
                self._winmm.midiOutUnprepareHeader(self._handle, ctypes.byref(hdr), size)
        return {"ok": True, "bytes": len(data)}

    def close(self) -> None:
        with self._lock:
            if not self._open:
                return
            self._winmm.midiOutReset(self._handle)
            self._winmm.midiOutClose(self._handle)
            self._open = False


class MidiInPort:
    """midiIn with a pool of SysEx buffers, a driver-safe callback, and strict teardown."""

    def __init__(
        self,
        port_id: int,
        on_sysex: Callable[[bytes], None],
        on_short: Callable[[int, int], None] | None = None,
        winmm: Any = None,
        n_buffers: int = 8,
        buffer_size: int = 1024,
    ) -> None:
        self.port_id = port_id
        self._winmm = winmm if winmm is not None else default_winmm()
        self._on_sysex = on_sysex
        self._on_short = on_short
        self._handle = ctypes.c_void_p()
        self._n = n_buffers
        self._size = buffer_size
        self._bufs: list[Any] = []
        self._hdrs: list[MIDIHDR] = []
        self._by_addr: dict[int, MIDIHDR] = {}
        self._q: "queue.Queue[tuple[int, int, int] | None]" = queue.Queue()
        self._lock = threading.Lock()
        self._closing = False
        self._open = False
        self._worker: threading.Thread | None = None
        self._cb = MidiInProc(self._dispatch)  # keep a reference: the driver holds a raw pointer
        self.dropped = 0

    @property
    def is_open(self) -> bool:
        return self._open

    # Driver thread: enqueue only.
    def _dispatch(self, handle: Any, msg: int, instance: int, p1: int, p2: int) -> None:
        if msg in (MIM_DATA, MIM_LONGDATA, MIM_LONGERROR):
            self._q.put((msg, p1, p2))

    def open(self) -> dict[str, Any]:
        if self._winmm is None:
            return _err("UNSUPPORTED_OS", "Windows winmm.dll is required for MIDI.")
        cb_ptr = ctypes.cast(self._cb, ctypes.c_void_p).value
        rc = self._winmm.midiInOpen(ctypes.byref(self._handle), self.port_id, cb_ptr, 0, CALLBACK_FUNCTION)
        if rc != MMSYSERR_NOERROR:
            return _err("MIDI_IN_OPEN_FAILED", f"midiInOpen({self.port_id}) failed with winmm error {rc}.")
        self._open = True
        self._closing = False
        try:
            for _ in range(self._n):
                buf = ctypes.create_string_buffer(self._size)
                hdr = MIDIHDR(lpData=ctypes.addressof(buf), dwBufferLength=self._size)
                if self._winmm.midiInPrepareHeader(self._handle, ctypes.byref(hdr), ctypes.sizeof(hdr)) != MMSYSERR_NOERROR:
                    raise OSError("midiInPrepareHeader failed")
                self._bufs.append(buf)
                self._hdrs.append(hdr)
                self._by_addr[ctypes.addressof(hdr)] = hdr
                if self._winmm.midiInAddBuffer(self._handle, ctypes.byref(hdr), ctypes.sizeof(hdr)) != MMSYSERR_NOERROR:
                    raise OSError("midiInAddBuffer failed")
            self._worker = threading.Thread(target=self._work, name="fla-midi-in", daemon=True)
            self._worker.start()
            if self._winmm.midiInStart(self._handle) != MMSYSERR_NOERROR:
                raise OSError("midiInStart failed")
        except OSError as exc:
            self.close()
            return _err("MIDI_IN_OPEN_FAILED", str(exc))
        return {"ok": True}

    def _work(self) -> None:
        pending = bytearray()
        while True:
            item = self._q.get()
            if item is None:
                return
            msg, p1, p2 = item
            if msg == MIM_DATA:
                if self._on_short is not None:
                    try:
                        self._on_short(p1 & 0xFFFFFF, p2)
                    except Exception:
                        pass
                continue
            hdr = self._by_addr.get(p1)
            if hdr is None:
                self.dropped += 1
                continue
            n = int(hdr.dwBytesRecorded)
            if n:
                pending += ctypes.string_at(hdr.lpData, n)
                if pending and pending[-1] == 0xF7:
                    data, pending = bytes(pending), bytearray()
                    try:
                        self._on_sysex(data)
                    except Exception:
                        pass
            with self._lock:
                if not self._closing and self._open:
                    hdr.dwBytesRecorded = 0
                    self._winmm.midiInAddBuffer(self._handle, ctypes.byref(hdr), ctypes.sizeof(hdr))

    def close(self) -> None:
        with self._lock:
            if not self._open:
                return
            self._closing = True
            self._winmm.midiInStop(self._handle)
            self._winmm.midiInReset(self._handle)
        # let the worker drain returned buffers (it will not re-add them)
        deadline = time.monotonic() + 0.5
        while not self._q.empty() and time.monotonic() < deadline:
            time.sleep(0.002)
        with self._lock:
            for hdr in self._hdrs:
                self._winmm.midiInUnprepareHeader(self._handle, ctypes.byref(hdr), ctypes.sizeof(hdr))
            self._winmm.midiInClose(self._handle)
            self._open = False
        self._q.put(None)
        if self._worker is not None and self._worker is not threading.current_thread():
            self._worker.join(timeout=1.0)
        self._hdrs.clear()
        self._bufs.clear()
        self._by_addr.clear()
