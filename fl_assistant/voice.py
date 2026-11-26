"""Local "Hey Studio" wake-word loop: energy VAD -> faster-whisper -> wake phrase -> recording gate -> router.

Singing safety while FL is recording (FLState.recording=True):
* only the words "stop" or "cut" (after the wake phrase) are accepted,
* the transcription confidence must be high (>= 0.80),
* the segment must not look sung (long, steady-pitch voiced notes),
* and nothing is spoken back (TTS is muted while recording so it can't leak into the take).
Everything else is ignored, so singing "hey, studio lights..." never stops a take.

``faster-whisper`` (already installed) is loaded lazily; its model downloads once on first use.
"""

from __future__ import annotations

import difflib
import math
import re
import threading
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Protocol

import numpy as np

from .coach import yin_track

WAKE_PHRASE = "hey studio"
WAKE_VARIANTS = ("hey studio", "hi studio", "hay studio", "a studio", "hey studios", "okay studio", "ok studio", "hey, studio")
RECORDING_ALLOWED = {"stop", "cut"}
RECORDING_MIN_CONFIDENCE = 0.80


# --------------------------------------------------------------------------------------- VAD
class EnergyVAD:
    """Adaptive-noise-floor energy VAD on fixed frames; emits whole speech segments."""

    def __init__(self, sample_rate: int = 16000, frame_ms: int = 30, margin_db: float = 9.0, min_abs_dbfs: float = -50.0,
                 start_frames: int = 3, hangover_ms: int = 400, max_segment_s: float = 6.0, pre_roll_ms: int = 150) -> None:
        self.sr = sample_rate
        self.frame = int(sample_rate * frame_ms / 1000)
        self.margin = margin_db
        self.min_abs = min_abs_dbfs
        self.start_frames = start_frames
        self.hang = max(1, hangover_ms // frame_ms)
        self.max_frames = int(max_segment_s * 1000 / frame_ms)
        self.noise_db = -60.0
        self._buf = np.zeros(0, dtype=np.float32)
        self._pre: deque[np.ndarray] = deque(maxlen=max(1, pre_roll_ms // frame_ms))
        self._seg: list[np.ndarray] = []
        self._voiced_run = 0
        self._silent_run = 0
        self.in_speech = False

    def _frame_db(self, f: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(f.astype(np.float64) ** 2)))
        return 20 * math.log10(rms) if rms > 1e-9 else -120.0

    def feed(self, samples: np.ndarray) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        x = np.asarray(samples, dtype=np.float32)
        if not np.all(np.isfinite(x)):
            x = np.nan_to_num(x)
        self._buf = np.concatenate([self._buf, x])
        while len(self._buf) >= self.frame:
            f, self._buf = self._buf[: self.frame], self._buf[self.frame :]
            db = self._frame_db(f)
            voiced = db > max(self.noise_db + self.margin, self.min_abs)
            if not self.in_speech:
                if voiced:
                    self._voiced_run += 1
                    self._pre.append(f)
                    if self._voiced_run >= self.start_frames:
                        self.in_speech = True
                        self._seg = list(self._pre)
                        self._silent_run = 0
                else:
                    self._voiced_run = 0
                    self.noise_db = 0.95 * self.noise_db + 0.05 * db if db > -110 else self.noise_db
                    self._pre.append(f)
            else:
                self._seg.append(f)
                self._silent_run = 0 if voiced else self._silent_run + 1
                if self._silent_run >= self.hang or len(self._seg) >= self.max_frames:
                    out.append(np.concatenate(self._seg))
                    self._seg, self.in_speech, self._voiced_run = [], False, 0
        return out


# --------------------------------------------------------------------------------------- wake phrase
def _norm_words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split()


def match_wake(transcript: str, threshold: float = 0.80) -> tuple[bool, str]:
    """Return (matched, command_after_wake). Fuzzy on the first two/three words only."""
    words = _norm_words(transcript)
    for n in (2, 3):
        if len(words) < n:
            continue
        head = " ".join(words[:n])
        for v in WAKE_VARIANTS:
            if difflib.SequenceMatcher(None, head, v.replace(",", "")).ratio() >= threshold:
                return True, " ".join(words[n:])
    return False, ""


# --------------------------------------------------------------------------------------- singing detector
def looks_sung(segment: np.ndarray, sr: int) -> dict[str, Any]:
    """Heuristic speech-vs-singing: singing has long, steady-pitch voiced stretches."""
    x = np.asarray(segment, dtype=np.float64)
    dur = len(x) / sr
    if dur < 0.4:
        return {"singing": False, "reason": "short"}
    times, f0, _ = yin_track(x, sr, fmin=80, fmax=1000, hop_s=0.01)
    voiced = np.isfinite(f0)
    vr = float(voiced.mean()) if len(voiced) else 0.0
    runs, cur = [], 0
    steady = 0
    midi = np.where(voiced, 69 + 12 * np.log2(np.where(voiced, f0, 440.0) / 440.0), np.nan)
    for i in range(len(midi)):
        if voiced[i] and (cur == 0 or abs(midi[i] - midi[i - 1]) < 0.35):
            cur += 1
        else:
            if cur:
                runs.append(cur)
            cur = 1 if voiced[i] else 0
    if cur:
        runs.append(cur)
    longest = max(runs) * 0.01 if runs else 0.0
    steady = sum(r for r in runs if r * 0.01 >= 0.25) * 0.01
    singing = dur >= 0.8 and vr >= 0.6 and (longest >= 0.45 or steady / dur >= 0.45)
    return {"singing": bool(singing), "voiced_ratio": round(vr, 2), "longest_steady_s": round(longest, 2), "duration_s": round(dur, 2)}


# --------------------------------------------------------------------------------------- gate
@dataclass
class GateDecision:
    allow: bool
    command: str
    reason: str


def gate(transcript: str, confidence: float, recording: bool, singing: bool) -> GateDecision:
    matched, cmd = match_wake(transcript)
    if not matched:
        return GateDecision(False, "", "no wake phrase")
    cmd = cmd.strip()
    if not cmd:
        return GateDecision(False, "", "wake phrase without a command")
    if not math.isfinite(confidence):
        return GateDecision(False, cmd, "invalid confidence")
    if recording:
        word = cmd.split()[0] if cmd.split() else ""
        if cmd not in RECORDING_ALLOWED and word not in RECORDING_ALLOWED:
            return GateDecision(False, cmd, "recording: only 'stop' or 'cut' are accepted")
        if confidence < RECORDING_MIN_CONFIDENCE:
            return GateDecision(False, cmd, f"recording: confidence {confidence:.2f} < {RECORDING_MIN_CONFIDENCE}")
        if singing:
            return GateDecision(False, cmd, "recording: segment sounds sung")
        return GateDecision(True, "stop recording" if word == "cut" else "stop", "recording stop")
    return GateDecision(True, cmd, "ok")


# --------------------------------------------------------------------------------------- transcription & TTS
class Transcriber(Protocol):
    def __call__(self, audio: np.ndarray, sr: int) -> tuple[str, float]: ...


class FasterWhisperTranscriber:
    """Lazy faster-whisper (CPU int8). Confidence = exp(avg_logprob) * (1 - no_speech_prob)."""

    def __init__(self, model: str = "tiny.en", compute_type: str = "int8", device: str = "cpu") -> None:
        self.model_name = model
        self.compute_type = compute_type
        self.device = device
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            self._model = WhisperModel(self.model_name, device=self.device, compute_type=self.compute_type)
        return self._model

    def __call__(self, audio: np.ndarray, sr: int) -> tuple[str, float]:
        x = np.asarray(audio, dtype=np.float32)
        if sr != 16000:
            from scipy.signal import resample_poly

            g = math.gcd(16000, sr)
            x = resample_poly(x, 16000 // g, sr // g).astype(np.float32)
        segments, _ = self._load().transcribe(x, language="en", beam_size=1, vad_filter=False, without_timestamps=True,
                                              condition_on_previous_text=False)
        segs = list(segments)
        if not segs:
            return "", 0.0
        text = " ".join(s.text.strip() for s in segs)
        conf = float(np.mean([math.exp(s.avg_logprob) * (1.0 - s.no_speech_prob) for s in segs]))
        return text, max(0.0, min(1.0, conf))


class TTS:
    """Windows SAPI speech (pywin32, already installed). Muted while FL records."""

    def __init__(self, recording_fn: Callable[[], bool], speaker: Any = None) -> None:
        self.recording_fn = recording_fn
        self._speaker = speaker
        self.spoken: list[str] = []
        self.muted_count = 0

    def _voice(self) -> Any:
        if self._speaker is None:
            try:
                import win32com.client  # type: ignore[import-not-found]

                self._speaker = win32com.client.Dispatch("SAPI.SpVoice")
            except Exception:
                self._speaker = False
        return self._speaker

    def speak(self, text: str) -> dict[str, Any]:
        if self.recording_fn():
            self.muted_count += 1
            return {"ok": True, "spoken": False, "reason": "muted while recording"}
        v = self._voice()
        if not v:
            return {"ok": False, "spoken": False, "reason": "no TTS engine"}
        try:
            v.Speak(str(text)[:300], 1)  # 1 = SVSFlagsAsync
        except Exception as exc:
            return {"ok": False, "spoken": False, "reason": str(exc)}
        self.spoken.append(text)
        return {"ok": True, "spoken": True}


# --------------------------------------------------------------------------------------- loop
class VoiceLoop:
    """Wire mic frames -> VAD -> transcriber -> gate -> router (handle_utterance) -> TTS."""

    def __init__(self, transcriber: Transcriber, router: Callable[[str], dict[str, Any]], recording_fn: Callable[[], bool],
                 tts: TTS | None = None, sample_rate: int = 16000, vad: EnergyVAD | None = None) -> None:
        self.transcriber = transcriber
        self.router = router
        self.recording_fn = recording_fn
        self.tts = tts
        self.sr = sample_rate
        self.vad = vad or EnergyVAD(sample_rate)
        self.events: list[dict[str, Any]] = []
        self._stop = threading.Event()

    def process(self, samples: np.ndarray) -> list[dict[str, Any]]:
        out = []
        for seg in self.vad.feed(samples):
            recording = bool(self.recording_fn())
            sung = looks_sung(seg, self.sr)["singing"] if recording else False
            text, conf = self.transcriber(seg, self.sr)
            d = gate(text, conf, recording, sung)
            ev: dict[str, Any] = {"heard": text, "confidence": round(conf, 2), "recording": recording, "singing": sung,
                                  "allowed": d.allow, "command": d.command, "reason": d.reason}
            if d.allow:
                reply = self.router(d.command)
                ev["reply"] = reply.get("reply")
                if self.tts is not None and reply.get("reply"):
                    ev["tts"] = self.tts.speak(reply["reply"])
            self.events.append(ev)
            out.append(ev)
        return out

    def run(self, frames: Iterable[np.ndarray]) -> None:
        for f in frames:
            if self._stop.is_set():
                break
            self.process(f)

    def stop(self) -> None:
        self._stop.set()


def mic_frames(stream: Any, poll_s: float = 0.02, stop: threading.Event | None = None) -> Iterable[np.ndarray]:
    """Yield float32 frames from ``WaveInStream`` (16-bit mono)."""
    import time as _t

    while stop is None or not stop.is_set():
        for raw in stream.read_ready():
            yield np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        _t.sleep(poll_s)
