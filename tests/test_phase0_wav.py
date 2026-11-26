"""Phase 0 — numpy RIFF reader: PCM 8/16/24/32, IEEE float 32/64, EXTENSIBLE, truncated/corrupt files."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pytest

from fl_assistant.analyzer import _read_wav, analyze_wav, check_distribution_readiness

PCM, FLOAT, EXT = 1, 3, 0xFFFE
_GUID_TAIL = b"\x00\x00\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"


def _encode(x: np.ndarray, tag: int, bits: int) -> bytes:
    flat = np.asarray(x, dtype=np.float64).reshape(-1)
    if tag == FLOAT:
        return flat.astype("<f4" if bits == 32 else "<f8").tobytes()
    c = np.clip(flat, -1.0, 1.0)
    if bits == 8:
        return (np.round(c * 127) + 128).astype(np.uint8).tobytes()
    if bits == 16:
        return np.round(c * 32767).astype("<i2").tobytes()
    if bits == 24:
        v = np.round(c * 8388607).astype("<i4")
        return np.frombuffer(v.tobytes(), np.uint8).reshape(-1, 4)[:, :3].tobytes()
    if bits == 32:
        return np.round(c * 2147483647).astype("<i4").tobytes()
    raise ValueError(bits)


def riff(
    path: Path,
    x: np.ndarray,
    sr: int,
    tag: int = PCM,
    bits: int = 16,
    extensible: bool = False,
    extra_chunk: bytes | None = None,
    declared_data: int | None = None,
    truncate_to: int | None = None,
    raw_data: bytes | None = None,
    channels: int | None = None,
) -> Path:
    x = np.asarray(x)
    ch = channels if channels is not None else (1 if x.ndim == 1 else x.shape[1])
    data = raw_data if raw_data is not None else _encode(x, tag, bits)
    block = ch * bits // 8
    if extensible:
        fmt = struct.pack("<HHIIHHHHI", EXT, ch, sr, sr * block, block, bits, 22, bits, 0) + struct.pack("<H", tag) + _GUID_TAIL
    else:
        fmt = struct.pack("<HHIIHH", tag, ch, sr, sr * block, block, bits)
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    if extra_chunk is not None:
        body += b"LIST" + struct.pack("<I", len(extra_chunk)) + extra_chunk + (b"\x00" if len(extra_chunk) % 2 else b"")
    dl = len(data) if declared_data is None else declared_data
    body += b"data" + struct.pack("<I", dl) + data
    blob = b"RIFF" + struct.pack("<I", len(body)) + body
    if truncate_to is not None:
        blob = blob[:truncate_to]
    path.write_bytes(blob)
    return path


def tone(f: float, db: float, dur: float, sr: int, stereo: bool = True) -> np.ndarray:
    t = np.arange(int(dur * sr)) / sr
    x = (10 ** (db / 20)) * np.sin(2 * np.pi * f * t)
    return np.stack([x, x], 1) if stereo else x


@pytest.mark.parametrize("tag,bits,tol", [(PCM, 8, 0.02), (PCM, 16, 1e-4), (PCM, 24, 1e-6), (PCM, 32, 1e-6), (FLOAT, 32, 1e-6), (FLOAT, 64, 1e-6)])
@pytest.mark.parametrize("extensible", [False, True])
def test_formats_decode_to_same_signal(tmp_path, tag, bits, tol, extensible):
    x = tone(1000, -6.0206, 0.25, 48000)
    p = riff(tmp_path / "t.wav", x, 48000, tag=tag, bits=bits, extensible=extensible)
    audio, sr = _read_wav(p)
    assert sr == 48000 and audio.shape == x.shape and audio.dtype == np.float32
    assert np.max(np.abs(audio - x)) < tol + 1.0 / 128 * (bits == 8)


def test_float_wav_over_full_scale_is_preserved_and_flagged(tmp_path):
    x = tone(440, 3.0, 0.5, 48000)  # +3 dBFS, legal in a float render
    p = riff(tmp_path / "hot.wav", x, 48000, tag=FLOAT, bits=32)
    res = analyze_wav(p, mode="master")
    assert res["ok"] is True
    assert 2.9 <= res["metrics"]["peak_dbfs"] <= 3.1
    assert res["metrics"]["clipped_samples"] > 0
    assert any("Clipping" in tip["issue"] for tip in res["coaching"])


def test_non_finite_float_samples_are_zeroed(tmp_path):
    x = tone(440, -12, 0.5, 48000)
    x[100, 0] = np.nan
    x[200, 1] = np.inf
    p = riff(tmp_path / "nan.wav", x, 48000, tag=FLOAT, bits=32)
    audio, _ = _read_wav(p)
    assert np.isfinite(audio).all() and audio[100, 0] == 0.0 and audio[200, 1] == 0.0
    assert analyze_wav(p)["ok"] is True


def test_odd_sized_chunk_before_data_is_skipped_with_padding(tmp_path):
    x = tone(440, -12, 0.2, 44100, stereo=False)
    p = riff(tmp_path / "list.wav", x, 44100, extra_chunk=b"INFOabc")  # 7 bytes -> padded
    audio, sr = _read_wav(p)
    assert sr == 44100 and audio.shape == (len(x), 1)


def test_truncated_and_streaming_headers_use_available_whole_frames(tmp_path):
    x = tone(440, -12, 0.5, 48000)
    full = riff(tmp_path / "full.wav", x, 48000)
    size = full.stat().st_size
    cut = riff(tmp_path / "cut.wav", x, 48000, truncate_to=size - 4001)  # ends mid-frame
    audio, _ = _read_wav(cut)
    assert audio.shape[0] == (len(x) * 4 - 4001) // 4
    stream = riff(tmp_path / "stream.wav", x, 48000, declared_data=0xFFFFFFFF)
    assert _read_wav(stream)[0].shape == x.shape
    zero = riff(tmp_path / "zero.wav", x, 48000, declared_data=0)
    assert _read_wav(zero)[0].shape == x.shape


@pytest.mark.parametrize(
    "maker,needle",
    [
        (lambda p: p.write_bytes(b""), "RIFF"),
        (lambda p: p.write_bytes(b"\x00" * 4096), "RIFF"),
        (lambda p: p.write_bytes(b"RIFF\x04\x00\x00\x00WAVE"), "fmt"),
        (lambda p: riff(p, np.zeros(0), 48000), "no audio"),
        (lambda p: riff(p, tone(440, -12, 0.1, 48000), 48000, tag=2), "format tag"),
        (lambda p: riff(p, np.zeros(100), 1, bits=8), "sample rate"),
        (lambda p: riff(p, np.zeros(100), 10**6), "sample rate"),
        (lambda p: riff(p, np.zeros(100), 48000, channels=0, raw_data=b"\x00" * 200), "channel"),
        (lambda p: riff(p, np.zeros(100), 48000, bits=12, raw_data=b"\x00" * 200), "bit depth"),
        (lambda p: riff(p, np.zeros(100), 48000, tag=FLOAT, bits=16, raw_data=b"\x00" * 200), "bit depth"),
    ],
)
def test_corrupt_files_return_structured_error(tmp_path, maker, needle):
    p = tmp_path / "bad.wav"
    maker(p)
    res = analyze_wav(p)
    assert res["ok"] is False and res["code"] == "WAV_READ_ERROR"
    assert needle.lower() in res["message"].lower()


def test_lufs_reference_997hz_minus23_stereo(tmp_path):
    # EBU Tech 3341 style: 997 Hz sine at -23 dBFS in both channels -> -23.0 LUFS (+/-0.1 LU).
    for sr in (48000, 44100, 96000):
        p = riff(tmp_path / f"ref_{sr}.wav", tone(997, -23, 10, sr), sr, tag=FLOAT, bits=32)
        lufs = analyze_wav(p)["metrics"]["integrated_lufs"]
        assert math.isclose(lufs, -23.0, abs_tol=0.1), (sr, lufs)


def test_true_peak_detects_intersample_peak(tmp_path):
    sr = 48000
    n = np.arange(sr)
    x = 0.99 * np.sin(2 * np.pi * (sr / 4) * n / sr + np.pi / 4)  # samples at 0.70, true peak 0.99
    p = riff(tmp_path / "isp.wav", np.stack([x, x], 1), sr, tag=FLOAT, bits=32)
    m = analyze_wav(p)["metrics"]
    assert m["peak_dbfs"] < -2.9
    assert m["true_peak_dbtp"] > -0.6


def test_distribution_on_float_master(tmp_path):
    p = riff(tmp_path / "master.wav", tone(1000, -10, 3, 44100), 44100, tag=FLOAT, bits=32)
    res = check_distribution_readiness(p, platform="spotify")
    assert res["ok"] is True and "spotify" in res["platforms"]


def test_reader_opens_read_only(tmp_path, monkeypatch):
    import builtins

    p = riff(tmp_path / "ro.wav", tone(440, -12, 0.1, 48000), 48000)
    modes: list[str] = []
    real_open = builtins.open

    def spy(file, mode="r", *a, **k):
        if str(file) == str(p):
            modes.append(mode)
        return real_open(file, mode, *a, **k)

    monkeypatch.setattr(builtins, "open", spy)
    _read_wav(p)
    assert modes == ["rb"]
