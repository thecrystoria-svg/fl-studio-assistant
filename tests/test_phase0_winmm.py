"""Phase 0 — winmm waveIn teardown order on every failure path, and MIDI send validation (fake winmm)."""

from __future__ import annotations

import ctypes

import pytest

import fl_assistant.win_audio_midi as wam

WAVERR_STILLPLAYING = 33


class FakeWaveIn:
    """Mimics the winmm state machine closely enough to catch leaked/prepared headers."""

    def __init__(self, fail: dict[str, int] | None = None, devices: int = 1) -> None:
        self.fail = fail or {}
        self.devices = devices
        self.log: list[str] = []
        self.opened = self.prepared = self.queued = False
        self.close_rc: int | None = None
        self._hdr = None

    def waveInGetNumDevs(self):
        return self.devices

    def waveInOpen(self, ph, dev, pwfx, cb, inst, flags):
        self.log.append("open")
        rc = self.fail.get("open", 0)
        self.opened = rc == 0
        return rc

    def waveInPrepareHeader(self, h, phdr, size):
        self.log.append("prepare")
        rc = self.fail.get("prepare", 0)
        self.prepared = rc == 0
        return rc

    def waveInAddBuffer(self, h, phdr, size):
        self.log.append("add")
        rc = self.fail.get("add", 0)
        if rc == 0:
            self.queued = True
            self._hdr = phdr._obj
        return rc

    def waveInStart(self, h):
        self.log.append("start")
        rc = self.fail.get("start", 0)
        if rc == 0 and self._hdr is not None:
            self._hdr.dwBytesRecorded = self._hdr.dwBufferLength
            self._hdr.dwFlags |= wam.WHDR_DONE
        return rc

    def waveInStop(self, h):
        self.log.append("stop")
        return 0

    def waveInReset(self, h):
        self.log.append("reset")
        self.queued = False
        return 0

    def waveInUnprepareHeader(self, h, phdr, size):
        self.log.append("unprepare")
        if self.queued:
            return WAVERR_STILLPLAYING
        self.prepared = False
        return 0

    def waveInClose(self, h):
        self.log.append("close")
        if self.queued or self.prepared:
            self.close_rc = WAVERR_STILLPLAYING
            return WAVERR_STILLPLAYING
        self.opened = False
        self.close_rc = 0
        return 0


@pytest.mark.parametrize(
    "fail,code,expected_log",
    [
        ({"open": 4}, "MIC_OPEN_FAILED", ["open"]),
        ({"prepare": 5}, "MIC_BUFFER_ERROR", ["open", "prepare", "close"]),
        ({"add": 5}, "MIC_BUFFER_ERROR", ["open", "prepare", "add", "unprepare", "close"]),
        ({"start": 5}, "MIC_START_FAILED", ["open", "prepare", "add", "start", "stop", "reset", "unprepare", "close"]),
    ],
)
def test_wavein_failure_paths_release_everything(monkeypatch, fail, code, expected_log):
    fake = FakeWaveIn(fail=fail)
    monkeypatch.setattr(wam, "_get_winmm", lambda: fake)
    res = wam.test_microphone_signal(device_id=0, duration_sec=0.3)
    assert res["ok"] is False and res["code"] == code
    assert fake.log == expected_log
    assert fake.opened is False and fake.prepared is False and fake.queued is False
    if "close" in fake.log:
        assert fake.close_rc == 0


def test_wavein_happy_path_order_and_result(monkeypatch):
    fake = FakeWaveIn()
    monkeypatch.setattr(wam, "_get_winmm", lambda: fake)
    res = wam.test_microphone_signal(device_id=0, duration_sec=0.3)
    assert res["ok"] is True and res["status"] == "silent"
    assert fake.log == ["open", "prepare", "add", "start", "stop", "reset", "unprepare", "close"]
    assert fake.close_rc == 0 and not fake.opened


@pytest.mark.parametrize(
    "kwargs,code",
    [
        ({"device_id": 5}, "INVALID_DEVICE_ID"),
        ({"device_id": -1}, "INVALID_DEVICE_ID"),
        ({"sample_rate": 10**10}, "INVALID_PARAMS"),
        ({"sample_rate": 1}, "INVALID_PARAMS"),
        ({"duration_sec": float("nan")}, "INVALID_PARAMS"),
        ({"duration_sec": "abc"}, "INVALID_PARAMS"),
    ],
)
def test_invalid_mic_params_never_open_the_device(monkeypatch, kwargs, code):
    fake = FakeWaveIn()
    monkeypatch.setattr(wam, "_get_winmm", lambda: fake)
    res = wam.test_microphone_signal(**kwargs)
    assert res["code"] == code
    assert fake.log == []


def test_no_input_devices(monkeypatch):
    fake = FakeWaveIn(devices=0)
    monkeypatch.setattr(wam, "_get_winmm", lambda: fake)
    assert wam.test_microphone_signal()["code"] == "NO_INPUT_DEVICE"


class FakeMidiOut:
    def __init__(self, send_rc: int = 0) -> None:
        self.log: list[str] = []
        self.send_rc = send_rc

    def midiOutOpen(self, ph, port, cb, inst, flags):
        self.log.append("open")
        return 0

    def midiOutShortMsg(self, h, dword):
        self.log.append("short")
        return self.send_rc

    def midiOutClose(self, h):
        self.log.append("close")
        return 0


@pytest.mark.parametrize("port,dword,code", [(-1, 0xB0, "INVALID_PORT"), (True, 0xB0, "INVALID_PORT"), ("1", 0xB0, "INVALID_PORT"), (0, 2**40, "INVALID_MESSAGE"), (0, -5, "INVALID_MESSAGE")])
def test_midi_send_validates_before_opening(monkeypatch, port, dword, code):
    fake = FakeMidiOut()
    monkeypatch.setattr(wam, "_get_winmm", lambda: fake)
    assert wam.send_midi_short(port, dword)["code"] == code
    assert fake.log == []


def test_midi_send_failure_still_closes(monkeypatch):
    fake = FakeMidiOut(send_rc=7)
    monkeypatch.setattr(wam, "_get_winmm", lambda: fake)
    assert wam.send_midi_short(0, wam.encode_midi_cc(16, 20, 127))["code"] == "MIDI_SEND_FAILED"
    assert fake.log == ["open", "short", "close"]


def test_module_imports_without_winreg_and_reports_unsupported(monkeypatch):
    monkeypatch.setattr(wam, "_get_winmm", lambda: None)
    assert wam.send_midi_short(0, 0)["code"] == "UNSUPPORTED_OS"
    assert wam.test_microphone_signal()["code"] == "UNSUPPORTED_OS"


def test_struct_layout_is_pointer_size_aware():
    # WAVEHDR: 2 pointers + 2 size_t + 4 DWORDs -> 48 bytes on 64-bit Windows, 32 on 32-bit.
    expected = 48 if ctypes.sizeof(ctypes.c_void_p) == 8 else 32
    if ctypes.sizeof(ctypes.c_ulong) == 4:  # Windows LLP64 (DWORD = 4 bytes)
        assert ctypes.sizeof(wam.WAVEHDR) == expected
