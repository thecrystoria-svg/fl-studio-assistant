"""Streaming loudness / true-peak / correlation meter and optional WASAPI loopback capture.

* ``kweight_sos(fs)`` derives the ITU-R BS.1770-4 K-weighting biquads for ANY sample rate from the analog
  prototype (shelf f0=1681.97 Hz, G=+3.9998 dB, Q=0.7072; high-pass f0=38.135 Hz, Q=0.5003). At 48 kHz it
  reproduces the standard's published coefficients.
* ``StreamingMeter`` keeps filter state across blocks, so feeding audio in any chunk sizes gives the same
  momentary (400 ms), short-term (3 s) and gated integrated LUFS as the offline analyzer.
* True peak uses 4x polyphase oversampling with a 32-sample overlap tail and a 12-sample reporting lag so
  inter-sample peaks at block edges are never missed.
* ``LoopbackCapture`` uses the optional ``pyaudiowpatch`` package (WASAPI loopback). Without it (the default:
  zero new installs) it returns LOOPBACK_UNAVAILABLE with a clear explanation instead of failing.
"""

from __future__ import annotations

import math
import threading
from collections import deque
from typing import Any, Callable

import numpy as np
from scipy import signal

_SHELF = (1681.974450955533, 3.999843853973347, 0.7071752369554196)
_HPF = (38.13547087602444, 0.5003270373238773)


def kweight_sos(fs: float) -> np.ndarray:
    f0, gain_db, q = _SHELF
    k = math.tan(math.pi * f0 / fs)
    vh = 10 ** (gain_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    shelf = [
        (vh + vb * k / q + k * k) / a0,
        2.0 * (k * k - vh) / a0,
        (vh - vb * k / q + k * k) / a0,
        1.0,
        2.0 * (k * k - 1.0) / a0,
        (1.0 - k / q + k * k) / a0,
    ]
    f0h, qh = _HPF
    k = math.tan(math.pi * f0h / fs)
    a0 = 1.0 + k / qh + k * k
    hpf = [1.0, -2.0, 1.0, 1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / qh + k * k) / a0]
    return np.array([shelf, hpf], dtype=np.float64)


_CH_WEIGHTS = (1.0, 1.0, 1.0, 0.0, 1.41, 1.41)  # L R C LFE Ls Rs (BS.1770)


def _lufs(ms: float) -> float:
    return -0.691 + 10.0 * math.log10(ms) if ms > 1e-12 else -120.0


class StreamingMeter:
    """Feed float blocks shaped (n,) or (n, channels); read ``snapshot()`` at any time."""

    SUB = 0.1  # 100 ms sub-blocks (400 ms gating blocks = 4 sub-blocks, 75 % overlap)
    TAIL = 32
    LAG = 12

    def __init__(self, sample_rate: int, channels: int = 2) -> None:
        if not (8000 <= sample_rate <= 384000) or not (1 <= channels <= 8):
            raise ValueError("Unsupported sample rate / channel count.")
        self.fs = int(sample_rate)
        self.ch = int(channels)
        self._sos = kweight_sos(self.fs)
        self._zi = np.zeros((self._sos.shape[0], 2, self.ch))
        self._w = np.array([_CH_WEIGHTS[i] if i < len(_CH_WEIGHTS) else 1.0 for i in range(self.ch)])
        self._sub_len = int(round(self.SUB * self.fs))
        self._acc = np.zeros(self.ch)
        self._acc_n = 0
        self._lr = np.zeros(3)  # sum L*R, L^2, R^2 for the current sub-block
        self._subs: deque[float] = deque(maxlen=30)
        self._corr_subs: deque[np.ndarray] = deque(maxlen=30)
        self._block_ms: list[float] = []  # every 400 ms gating block (for integrated)
        self._tail = np.zeros((0, self.ch))
        self.true_peak = 0.0
        self.sample_peak = 0.0
        self.samples = 0
        self._lock = threading.Lock()

    def process(self, block: np.ndarray) -> None:
        x = np.asarray(block, dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        if x.shape[1] != self.ch:
            raise ValueError(f"Expected {self.ch} channels, got {x.shape[1]}.")
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        with self._lock:
            self.samples += len(x)
            if len(x):
                self.sample_peak = max(self.sample_peak, float(np.max(np.abs(x))))
            self._true_peak(x)
            y, self._zi = signal.sosfilt(self._sos, x, axis=0, zi=self._zi)
            i = 0
            while i < len(y):
                take = min(self._sub_len - self._acc_n, len(y) - i)
                seg = y[i : i + take]
                self._acc += np.sum(seg * seg, axis=0)
                if self.ch >= 2:
                    raw = x[i : i + take]
                    self._lr += [float(np.sum(raw[:, 0] * raw[:, 1])), float(np.sum(raw[:, 0] ** 2)), float(np.sum(raw[:, 1] ** 2))]
                self._acc_n += take
                i += take
                if self._acc_n == self._sub_len:
                    self._close_sub()

    def _close_sub(self) -> None:
        ms = float(np.sum(self._w * self._acc) / self._sub_len)
        self._subs.append(ms)
        self._corr_subs.append(self._lr.copy())
        if len(self._subs) >= 4:
            self._block_ms.append(sum(list(self._subs)[-4:]) / 4.0)
        self._acc[:] = 0.0
        self._lr[:] = 0.0
        self._acc_n = 0

    def _true_peak(self, x: np.ndarray) -> None:
        if not len(x):
            return
        buf = np.concatenate([self._tail, x], axis=0)
        over = signal.resample_poly(buf, 4, 1, axis=0)
        start = max(0, (len(self._tail) - self.LAG) * 4)
        stop = max(start, (len(buf) - self.LAG) * 4)
        if stop > start:
            self.true_peak = max(self.true_peak, float(np.max(np.abs(over[start:stop]))))
        self._tail = buf[-self.TAIL :]

    def flush(self) -> None:
        """Account for the reporting lag at end of stream (call once when the source stops)."""
        with self._lock:
            if len(self._tail):
                over = signal.resample_poly(self._tail, 4, 1, axis=0)
                self.true_peak = max(self.true_peak, float(np.max(np.abs(over[max(0, (len(self._tail) - self.LAG) * 4) :]))))

    def integrated(self) -> float:
        blocks = np.array(self._block_ms)
        if not len(blocks):
            return _lufs(float(np.mean(self._subs))) if self._subs else -120.0
        lufs = -0.691 + 10 * np.log10(np.maximum(blocks, 1e-12))
        gated = blocks[lufs > -70.0]
        if not len(gated):
            return -120.0
        rel = _lufs(float(np.mean(gated))) - 10.0
        g2 = blocks[(lufs > -70.0) & (lufs > rel)]
        return _lufs(float(np.mean(g2 if len(g2) else gated)))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            subs = list(self._subs)
            mom = _lufs(sum(subs[-4:]) / len(subs[-4:])) if len(subs) >= 4 else None
            st = _lufs(sum(subs[-30:]) / len(subs[-30:])) if len(subs) >= 30 else None
            corr = None
            if self.ch >= 2 and self._corr_subs:
                s = np.sum(np.array(self._corr_subs), axis=0)
                denom = math.sqrt(s[1] * s[2])
                corr = round(float(s[0] / denom), 3) if denom > 1e-12 else None
            return {
                "momentary_lufs": None if mom is None else round(mom, 2),
                "short_term_lufs": None if st is None else round(st, 2),
                "integrated_lufs": round(self.integrated(), 2),
                "true_peak_dbtp": round(20 * math.log10(self.true_peak), 2) if self.true_peak > 1e-9 else -120.0,
                "sample_peak_dbfs": round(20 * math.log10(self.sample_peak), 2) if self.sample_peak > 1e-9 else -120.0,
                "correlation": corr,
                "seconds": round(self.samples / self.fs, 2),
            }

    def reset(self) -> None:
        self.__init__(self.fs, self.ch)  # type: ignore[misc]


# --------------------------------------------------------------------------------------- loopback
LOOPBACK_HELP = (
    "Live loopback metering is off: it needs the optional `pyaudiowpatch` package (pip install pyaudiowpatch) "
    "and FL Studio playing through FL Studio ASIO or a WASAPI/Primary Sound Driver device. Native interface ASIO "
    "drivers bypass the Windows mixer, so loopback hears silence; analyze exported WAVs or recorded takes instead."
)


def loopback_status() -> dict[str, Any]:
    try:
        import pyaudiowpatch  # type: ignore[import-not-found]  # noqa: F401
    except Exception:
        return {"ok": False, "code": "LOOPBACK_UNAVAILABLE", "available": False, "message": LOOPBACK_HELP}
    return {"ok": True, "available": True, "message": "pyaudiowpatch present: WASAPI loopback can be started."}


class LoopbackCapture:
    """Optional WASAPI loopback -> StreamingMeter. All failures degrade to a structured error."""

    def __init__(self, on_block: Callable[[np.ndarray, int], None] | None = None, frames: int = 1024) -> None:
        self.on_block = on_block
        self.frames = frames
        self.meter: StreamingMeter | None = None
        self._pa: Any = None
        self._stream: Any = None

    def start(self) -> dict[str, Any]:
        st = loopback_status()
        if not st["ok"]:
            return st
        try:
            import pyaudiowpatch as pyaudio  # type: ignore[import-not-found]

            self._pa = pyaudio.PyAudio()
            dev = self._pa.get_default_wasapi_loopback()
            rate, ch = int(dev["defaultSampleRate"]), int(dev["maxInputChannels"])
            self.meter = StreamingMeter(rate, ch)

            def cb(in_data: bytes, frame_count: int, time_info: Any, status: int) -> tuple[None, int]:
                block = np.frombuffer(in_data, dtype=np.float32).reshape(-1, ch)
                self.meter.process(block)  # type: ignore[union-attr]
                if self.on_block is not None:
                    self.on_block(block, rate)
                return (None, pyaudio.paContinue)

            self._stream = self._pa.open(format=pyaudio.paFloat32, channels=ch, rate=rate, input=True,
                                         input_device_index=dev["index"], frames_per_buffer=self.frames, stream_callback=cb)
            return {"ok": True, "device": dev.get("name"), "sample_rate": rate, "channels": ch}
        except Exception as exc:
            self.stop()
            return {"ok": False, "code": "LOOPBACK_FAILED", "message": f"{exc}. {LOOPBACK_HELP}"}

    def stop(self) -> None:
        try:
            if self._stream is not None:
                self._stream.stop_stream()
                self._stream.close()
            if self._pa is not None:
                self._pa.terminate()
        finally:
            self._stream = None
            self._pa = None
