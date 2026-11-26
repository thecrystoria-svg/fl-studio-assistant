"""Zero-dependency Windows audio, ASIO, registry, and MIDI inspection via winmm.dll and winreg."""

from __future__ import annotations

import ctypes
import math
import os
import struct
import time

try:  # Windows only; keep the module importable (and testable) on other OSes.
    import winreg  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - non-Windows hosts
    winreg = None  # type: ignore[assignment]
from ctypes import wintypes
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

# Windows Multimedia API constants
MAXPNAMELEN = 32
CALLBACK_NULL = 0x00000000
WAVE_FORMAT_PCM = 1
WHDR_DONE = 0x00000001
MMSYSERR_NOERROR = 0


class MIDIOUTCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", wintypes.WORD),
        ("wPid", wintypes.WORD),
        ("vDriverVersion", wintypes.UINT),
        ("szPname", wintypes.WCHAR * MAXPNAMELEN),
        ("wTechnology", wintypes.WORD),
        ("wVoices", wintypes.WORD),
        ("wNotes", wintypes.WORD),
        ("wChannelMask", wintypes.WORD),
        ("dwSupport", wintypes.DWORD),
    ]


class MIDIINCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", wintypes.WORD),
        ("wPid", wintypes.WORD),
        ("vDriverVersion", wintypes.UINT),
        ("szPname", wintypes.WCHAR * MAXPNAMELEN),
        ("dwSupport", wintypes.DWORD),
    ]


class WAVEINCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", wintypes.WORD),
        ("wPid", wintypes.WORD),
        ("vDriverVersion", wintypes.UINT),
        ("szPname", wintypes.WCHAR * MAXPNAMELEN),
        ("dwFormats", wintypes.DWORD),
        ("wChannels", wintypes.WORD),
        ("wReserved1", wintypes.WORD),
    ]


class WAVEOUTCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", wintypes.WORD),
        ("wPid", wintypes.WORD),
        ("vDriverVersion", wintypes.UINT),
        ("szPname", wintypes.WCHAR * MAXPNAMELEN),
        ("dwFormats", wintypes.DWORD),
        ("wChannels", wintypes.WORD),
        ("wReserved1", wintypes.WORD),
        ("dwSupport", wintypes.DWORD),
    ]


class WAVEFORMATEX(ctypes.Structure):
    _fields_ = [
        ("wFormatTag", wintypes.WORD),
        ("nChannels", wintypes.WORD),
        ("nSamplesPerSec", wintypes.DWORD),
        ("nAvgBytesPerSec", wintypes.DWORD),
        ("nBlockAlign", wintypes.WORD),
        ("wBitsPerSample", wintypes.WORD),
        ("cbSize", wintypes.WORD),
    ]


class WAVEHDR(ctypes.Structure):
    _fields_ = [
        ("lpData", ctypes.c_char_p),
        ("dwBufferLength", wintypes.DWORD),
        ("dwBytesRecorded", wintypes.DWORD),
        ("dwUser", ctypes.c_size_t),
        ("dwFlags", wintypes.DWORD),
        ("dwLoops", wintypes.DWORD),
        ("lpNext", ctypes.c_void_p),
        ("reserved", ctypes.c_size_t),
    ]


@dataclass
class MidiPortInfo:
    id: int
    name: str
    direction: str  # "in" or "out"


@dataclass
class AudioDeviceInfo:
    id: int
    name: str
    direction: str  # "in" or "out"
    channels: int


def _get_winmm() -> ctypes.WinDLL | None:
    if os.name != "nt":
        return None
    return ctypes.windll.winmm


def list_midi_ports() -> dict[str, list[dict[str, Any]]]:
    """Enumerate Windows MIDI input and output ports."""
    winmm = _get_winmm()
    if winmm is None:
        return {"inputs": [], "outputs": []}

    inputs: list[dict[str, Any]] = []
    for idx in range(winmm.midiInGetNumDevs()):
        caps = MIDIINCAPSW()
        if winmm.midiInGetDevCapsW(idx, ctypes.byref(caps), ctypes.sizeof(caps)) == MMSYSERR_NOERROR:
            inputs.append(asdict(MidiPortInfo(id=idx, name=caps.szPname, direction="in")))

    outputs: list[dict[str, Any]] = []
    for idx in range(winmm.midiOutGetNumDevs()):
        caps = MIDIOUTCAPSW()
        if winmm.midiOutGetDevCapsW(idx, ctypes.byref(caps), ctypes.sizeof(caps)) == MMSYSERR_NOERROR:
            outputs.append(asdict(MidiPortInfo(id=idx, name=caps.szPname, direction="out")))

    return {"inputs": inputs, "outputs": outputs}


def list_audio_devices() -> dict[str, list[dict[str, Any]]]:
    """Enumerate Windows waveIn (microphones/interfaces) and waveOut (speakers/headphones)."""
    winmm = _get_winmm()
    if winmm is None:
        return {"inputs": [], "outputs": []}

    inputs: list[dict[str, Any]] = []
    for idx in range(winmm.waveInGetNumDevs()):
        caps = WAVEINCAPSW()
        if winmm.waveInGetDevCapsW(idx, ctypes.byref(caps), ctypes.sizeof(caps)) == MMSYSERR_NOERROR:
            inputs.append(
                asdict(AudioDeviceInfo(id=idx, name=caps.szPname, direction="in", channels=caps.wChannels))
            )

    outputs: list[dict[str, Any]] = []
    for idx in range(winmm.waveOutGetNumDevs()):
        caps = WAVEOUTCAPSW()
        if winmm.waveOutGetDevCapsW(idx, ctypes.byref(caps), ctypes.sizeof(caps)) == MMSYSERR_NOERROR:
            outputs.append(
                asdict(AudioDeviceInfo(id=idx, name=caps.szPname, direction="out", channels=caps.wChannels))
            )

    return {"inputs": inputs, "outputs": outputs}


def list_asio_drivers() -> list[str]:
    """Read registered ASIO drivers from the Windows Registry."""
    if os.name != "nt" or winreg is None:
        return []
    found: set[str] = set()
    reg_paths = [
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\ASIO"),
        (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\ASIO"),
    ]
    for root, subkey in reg_paths:
        try:
            with winreg.OpenKey(root, subkey) as key:
                count = winreg.QueryInfoKey(key)[0]
                for i in range(count):
                    found.add(winreg.EnumKey(key, i))
        except OSError:
            continue
    return sorted(found)


def detect_fl_studio() -> dict[str, Any]:
    """Detect FL Studio installation paths, user data folder, and registry settings."""
    docs_candidates = [
        Path.home() / "Documents" / "Image-Line" / "FL Studio",
        Path.home() / "OneDrive" / "Documents" / "Image-Line" / "FL Studio",
    ]
    user_data_dir = next((p for p in docs_candidates if p.exists()), None)

    install_candidates = [
        Path(r"C:\Program Files\Image-Line"),
        Path(r"C:\Program Files (x86)\Image-Line"),
    ]
    install_dir = next((p for p in install_candidates if p.exists()), None)

    reg_versions: list[str] = []
    audio_settings: dict[str, Any] = {}
    if os.name == "nt" and winreg is not None:
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Image-Line") as il_key:
                sub_count = winreg.QueryInfoKey(il_key)[0]
                for i in range(sub_count):
                    name = winreg.EnumKey(il_key, i)
                    if "FL Studio" in name:
                        reg_versions.append(name)
        except OSError:
            pass

        # Read audio device settings from the latest FL Studio registry key if present
        for ver_name in sorted(reg_versions, reverse=True):
            for suffix in (r"Devices\Audio", r"Audio"):
                try:
                    with winreg.OpenKey(
                        winreg.HKEY_CURRENT_USER, rf"Software\Image-Line\{ver_name}\{suffix}"
                    ) as audio_key:
                        val_count = winreg.QueryInfoKey(audio_key)[1]
                        for idx in range(val_count):
                            k, v, _ = winreg.EnumValue(audio_key, idx)
                            audio_settings[k] = v
                except OSError:
                    continue
            if audio_settings:
                break

    hardware_dir = (user_data_dir / "Settings" / "Hardware") if user_data_dir else None
    script_installed = bool(
        hardware_dir and (hardware_dir / "FLAssistant" / "device_FLAssistant.py").exists()
    )

    return {
        "installed": bool(install_dir or user_data_dir or reg_versions),
        "install_dir": str(install_dir) if install_dir else None,
        "user_data_dir": str(user_data_dir) if user_data_dir else None,
        "hardware_dir": str(hardware_dir) if hardware_dir else None,
        "script_installed": script_installed,
        "registry_versions": sorted(reg_versions),
        "audio_settings": audio_settings,
    }


def encode_midi_cc(channel: int, cc: int, value: int) -> int:
    """Pack a 3-byte MIDI Control Change message into a WinMM DWORD (little-endian)."""
    if not (1 <= channel <= 16):
        raise ValueError(f"MIDI channel must be 1..16, got {channel}")
    if not (0 <= cc <= 127):
        raise ValueError(f"MIDI CC must be 0..127, got {cc}")
    if not (0 <= value <= 127):
        raise ValueError(f"MIDI value must be 0..127, got {value}")
    status = 0xB0 | (channel - 1)
    return status | (cc << 8) | (value << 16)


def send_midi_short(port_id: int, message_dword: int) -> dict[str, Any]:
    """Open a Windows MIDI output port, send a short message, and close cleanly."""
    winmm = _get_winmm()
    if winmm is None:
        return {"ok": False, "code": "UNSUPPORTED_OS", "message": "Windows winmm.dll is required."}

    if not isinstance(port_id, int) or isinstance(port_id, bool) or port_id < 0:
        return {"ok": False, "code": "INVALID_PORT", "message": f"MIDI port id must be an integer >= 0, got {port_id!r}."}
    if not isinstance(message_dword, int) or not (0 <= message_dword <= 0xFFFFFF):
        return {"ok": False, "code": "INVALID_MESSAGE", "message": "Short MIDI message must fit in 3 bytes."}

    handle = wintypes.HANDLE()
    err = winmm.midiOutOpen(ctypes.byref(handle), port_id, 0, 0, CALLBACK_NULL)
    if err != MMSYSERR_NOERROR:
        return {
            "ok": False,
            "code": "MIDI_OPEN_FAILED",
            "message": f"Failed to open MIDI output port {port_id} (winmm error {err}).",
        }
    try:
        send_err = winmm.midiOutShortMsg(handle, wintypes.DWORD(message_dword))
        if send_err != MMSYSERR_NOERROR:
            return {
                "ok": False,
                "code": "MIDI_SEND_FAILED",
                "message": f"Failed to send MIDI message (winmm error {send_err}).",
            }
        return {"ok": True, "port_id": port_id, "message_dword": message_dword}
    finally:
        winmm.midiOutClose(handle)


def test_microphone_signal(device_id: int = 0, duration_sec: float = 1.2, sample_rate: int = 44100) -> dict[str, Any]:
    """Capture a short PCM sample from a Windows waveIn device and measure signal health."""
    winmm = _get_winmm()
    if winmm is None:
        return {"ok": False, "code": "UNSUPPORTED_OS", "message": "Mic test requires Windows winmm.dll."}

    num_devs = winmm.waveInGetNumDevs()
    if num_devs == 0:
        return {
            "ok": False,
            "code": "NO_INPUT_DEVICE",
            "message": "No microphone or audio input devices detected in Windows.",
        }
    if not (0 <= device_id < num_devs):
        return {
            "ok": False,
            "code": "INVALID_DEVICE_ID",
            "message": f"Device id {device_id} out of range (0..{num_devs - 1}).",
        }

    try:
        duration_sec = float(duration_sec)
        sample_rate = int(sample_rate)
    except (TypeError, ValueError):
        return {"ok": False, "code": "INVALID_PARAMS", "message": "duration_sec and sample_rate must be numbers."}
    if not math.isfinite(duration_sec):
        return {"ok": False, "code": "INVALID_PARAMS", "message": "duration_sec must be finite."}
    if not (8000 <= sample_rate <= 192000):
        return {"ok": False, "code": "INVALID_PARAMS", "message": "sample_rate must be 8000..192000 Hz."}
    duration_sec = max(0.3, min(duration_sec, 5.0))
    channels = 1
    bits = 16
    block_align = channels * (bits // 8)
    byte_rate = sample_rate * block_align
    num_samples = int(sample_rate * duration_sec)
    buf_bytes = num_samples * block_align

    wfx = WAVEFORMATEX(
        wFormatTag=WAVE_FORMAT_PCM,
        nChannels=channels,
        nSamplesPerSec=sample_rate,
        nAvgBytesPerSec=byte_rate,
        nBlockAlign=block_align,
        wBitsPerSample=bits,
        cbSize=0,
    )
    # Allocate BEFORE opening the device so an allocation failure can never leak an open handle.
    raw_buf = ctypes.create_string_buffer(buf_bytes)
    hdr = WAVEHDR(
        lpData=ctypes.cast(raw_buf, ctypes.c_char_p),
        dwBufferLength=buf_bytes,
        dwBytesRecorded=0,
        dwUser=0,
        dwFlags=0,
        dwLoops=0,
        lpNext=None,
        reserved=0,
    )
    hdr_size = ctypes.sizeof(hdr)

    h_wave_in = wintypes.HANDLE()
    err = winmm.waveInOpen(ctypes.byref(h_wave_in), device_id, ctypes.byref(wfx), 0, 0, CALLBACK_NULL)
    if err != MMSYSERR_NOERROR:
        return {
            "ok": False,
            "code": "MIC_OPEN_FAILED",
            "message": f"Could not open input device {device_id} (winmm error {err}). Check Windows mic privacy permissions.",
        }

    prepared = False
    queued = False
    failure: dict[str, Any] | None = None
    try:
        if winmm.waveInPrepareHeader(h_wave_in, ctypes.byref(hdr), hdr_size) != MMSYSERR_NOERROR:
            failure = {"ok": False, "code": "MIC_BUFFER_ERROR", "message": "Failed to prepare audio capture buffer."}
        else:
            prepared = True
            if winmm.waveInAddBuffer(h_wave_in, ctypes.byref(hdr), hdr_size) != MMSYSERR_NOERROR:
                failure = {"ok": False, "code": "MIC_BUFFER_ERROR", "message": "Failed to queue audio capture buffer."}
            else:
                queued = True
                if winmm.waveInStart(h_wave_in) != MMSYSERR_NOERROR:
                    failure = {"ok": False, "code": "MIC_START_FAILED", "message": "Failed to start audio capture."}
                else:
                    deadline = time.monotonic() + duration_sec + 1.0
                    while not (hdr.dwFlags & WHDR_DONE) and time.monotonic() < deadline:
                        time.sleep(0.03)
    finally:
        # Mandatory teardown order on EVERY path: stop/reset (returns queued buffers) ->
        # unprepare (only if prepared) -> close. Closing with a prepared/queued header fails
        # with WAVERR_STILLPLAYING and leaks the device handle.
        if queued:
            winmm.waveInStop(h_wave_in)
            winmm.waveInReset(h_wave_in)
        if prepared:
            winmm.waveInUnprepareHeader(h_wave_in, ctypes.byref(hdr), hdr_size)
        winmm.waveInClose(h_wave_in)

    if failure is not None:
        return failure

    recorded = hdr.dwBytesRecorded
    if recorded < 2:
        return {
            "ok": False,
            "code": "MIC_NO_DATA",
            "message": "Input device returned zero audio bytes. Check mute switch or Windows Privacy -> Microphone.",
        }

    sample_count = recorded // 2
    samples = struct.unpack(f"<{sample_count}h", raw_buf.raw[: sample_count * 2])
    peak_raw = max(abs(s) for s in samples)
    rms_raw = math.sqrt(sum(s * s for s in samples) / sample_count)
    clipped = sum(1 for s in samples if abs(s) >= 32700)

    peak_dbfs = round(20.0 * math.log10(max(peak_raw, 1) / 32768.0), 2)
    rms_dbfs = round(20.0 * math.log10(max(rms_raw, 1) / 32768.0), 2)

    if peak_dbfs < -65.0:
        status = "silent"
        advice = "Mic signal is near-silent. Check hardware mute, phantom power (+48V), gain knob, or Windows Microphone Privacy."
    elif clipped > 10 or peak_dbfs >= -0.3:
        status = "clipping"
        advice = "Input is clipping! Turn down your mic gain or Windows input level until peaks sit around -12 dB to -6 dB."
    elif peak_dbfs < -35.0:
        status = "quiet"
        advice = "Signal is audible but quiet. Increase mic/interface preamp gain slightly so peaks hit -12 dB to -6 dB."
    else:
        status = "healthy"
        advice = "Signal level looks clean and ready for recording in FL Studio."

    return {
        "ok": True,
        "device_id": device_id,
        "duration_sec": round(sample_count / sample_rate, 2),
        "sample_rate": sample_rate,
        "peak_dbfs": peak_dbfs,
        "rms_dbfs": rms_dbfs,
        "clipped_samples": clipped,
        "status": status,
        "advice": advice,
    }


class WaveInStream:
    """Continuous 16-bit mono mic capture (for the wake-word loop) using N rotating waveIn buffers.

    Polling (CALLBACK_NULL) keeps it simple and driver-safe. Teardown on every path:
    waveInStop -> waveInReset -> waveInUnprepareHeader (each prepared header) -> waveInClose.
    """

    def __init__(self, device_id: int = 0, sample_rate: int = 16000, block_ms: int = 100, n_buffers: int = 4, winmm: Any = None) -> None:
        self.device_id = device_id
        self.sample_rate = sample_rate
        self.block_bytes = int(sample_rate * block_ms / 1000) * 2
        self.n_buffers = n_buffers
        self._winmm = winmm if winmm is not None else _get_winmm()
        self._h = wintypes.HANDLE()
        self._bufs: list[Any] = []
        self._hdrs: list[WAVEHDR] = []
        self._prepared: list[WAVEHDR] = []
        self._open = False
        self._started = False

    def open(self) -> dict[str, Any]:
        w = self._winmm
        if w is None:
            return {"ok": False, "code": "UNSUPPORTED_OS", "message": "Mic streaming requires Windows winmm.dll."}
        if not (8000 <= self.sample_rate <= 48000):
            return {"ok": False, "code": "INVALID_PARAMS", "message": "sample_rate must be 8000..48000."}
        wfx = WAVEFORMATEX(wFormatTag=WAVE_FORMAT_PCM, nChannels=1, nSamplesPerSec=self.sample_rate,
                           nAvgBytesPerSec=self.sample_rate * 2, nBlockAlign=2, wBitsPerSample=16, cbSize=0)
        for _ in range(self.n_buffers):  # allocate before opening: no leaked handle on MemoryError
            buf = ctypes.create_string_buffer(self.block_bytes)
            self._bufs.append(buf)
            self._hdrs.append(WAVEHDR(lpData=ctypes.cast(buf, ctypes.c_char_p), dwBufferLength=self.block_bytes))
        rc = w.waveInOpen(ctypes.byref(self._h), self.device_id, ctypes.byref(wfx), 0, 0, CALLBACK_NULL)
        if rc != MMSYSERR_NOERROR:
            return {"ok": False, "code": "MIC_OPEN_FAILED", "message": f"waveInOpen failed (winmm error {rc}). Is the mic used exclusively by an ASIO driver?"}
        self._open = True
        for hdr in self._hdrs:
            if w.waveInPrepareHeader(self._h, ctypes.byref(hdr), ctypes.sizeof(hdr)) != MMSYSERR_NOERROR:
                self.close()
                return {"ok": False, "code": "MIC_BUFFER_ERROR", "message": "Failed to prepare capture buffers."}
            self._prepared.append(hdr)
            if w.waveInAddBuffer(self._h, ctypes.byref(hdr), ctypes.sizeof(hdr)) != MMSYSERR_NOERROR:
                self.close()
                return {"ok": False, "code": "MIC_BUFFER_ERROR", "message": "Failed to queue capture buffers."}
        if w.waveInStart(self._h) != MMSYSERR_NOERROR:
            self.close()
            return {"ok": False, "code": "MIC_START_FAILED", "message": "Failed to start capture."}
        self._started = True
        return {"ok": True}

    def read_ready(self) -> list[bytes]:
        """Return every completed block (oldest first) and re-queue its buffer."""
        out: list[bytes] = []
        if not self._started:
            return out
        for hdr, buf in zip(self._hdrs, self._bufs):
            if hdr.dwFlags & WHDR_DONE:
                n = int(hdr.dwBytesRecorded)
                if n:
                    out.append(buf.raw[:n])
                hdr.dwFlags &= ~WHDR_DONE
                hdr.dwBytesRecorded = 0
                self._winmm.waveInAddBuffer(self._h, ctypes.byref(hdr), ctypes.sizeof(hdr))
        return out

    def close(self) -> None:
        w = self._winmm
        if not self._open:
            return
        if self._started:
            w.waveInStop(self._h)
        w.waveInReset(self._h)
        for hdr in self._prepared:
            w.waveInUnprepareHeader(self._h, ctypes.byref(hdr), ctypes.sizeof(hdr))
        w.waveInClose(self._h)
        self._prepared.clear()
        self._open = self._started = False
