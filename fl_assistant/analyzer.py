"""DSP WAV analyzer with ITU-R BS.1770-4 LUFS, 4x True Peak, Sub-Bass Mono check, and FL coaching."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import signal

BANDS = [
    ("sub", "Sub (20-60 Hz)", 20.0, 60.0),
    ("bass", "Bass (60-200 Hz)", 60.0, 200.0),
    ("low_mid", "Low-Mid / Mud (200-500 Hz)", 200.0, 500.0),
    ("mid", "Mids (500-2000 Hz)", 500.0, 2000.0),
    ("presence", "Presence / Harshness (2-6 kHz)", 2000.0, 6000.0),
    ("air", "Air / Highs (6-16 kHz)", 6000.0, 16000.0),
]

# ITU-R BS.1770-4 K-weighting SOS coefficients defined strictly at 48,000 Hz
_BS1770_SOS_48K = np.array(
    [
        [1.53512485958697, -2.69169618940638, 1.19839281085285, 1.0, -1.69065929318241, 0.73248077421585],
        [1.0, -2.0, 1.0, 1.0, -1.99004745483398, 0.99007225036621],
    ],
    dtype=np.float64,
)


WAVE_FORMAT_PCM = 0x0001
WAVE_FORMAT_IEEE_FLOAT = 0x0003
WAVE_FORMAT_EXTENSIBLE = 0xFFFE
MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 384000
MAX_CHANNELS = 32


def _parse_wav_header(blob: bytes) -> tuple[int, int, int, int, int, int]:
    """Return (format_tag, channels, sample_rate, bits, data_offset, data_len) from a RIFF/RIFX-free WAVE blob."""
    if len(blob) < 12 or blob[0:4] != b"RIFF" or blob[8:12] != b"WAVE":
        raise ValueError("Not a RIFF/WAVE file.")
    pos = 12
    fmt: tuple[int, int, int, int] | None = None
    data_off = data_len = -1
    while pos + 8 <= len(blob):
        cid = blob[pos : pos + 4]
        size = int.from_bytes(blob[pos + 4 : pos + 8], "little")
        body = pos + 8
        if cid == b"fmt ":
            if size < 16 or body + 16 > len(blob):
                raise ValueError("Truncated fmt chunk.")
            tag = int.from_bytes(blob[body : body + 2], "little")
            ch = int.from_bytes(blob[body + 2 : body + 4], "little")
            sr = int.from_bytes(blob[body + 4 : body + 8], "little")
            bits = int.from_bytes(blob[body + 14 : body + 16], "little")
            if tag == WAVE_FORMAT_EXTENSIBLE:
                if size < 40 or body + 40 > len(blob):
                    raise ValueError("Truncated WAVE_FORMAT_EXTENSIBLE fmt chunk.")
                valid_bits = int.from_bytes(blob[body + 18 : body + 20], "little")
                tag = int.from_bytes(blob[body + 24 : body + 26], "little")  # first 2 bytes of SubFormat GUID
                bits = bits or valid_bits
            fmt = (tag, ch, sr, bits)
        elif cid == b"data":
            data_off = body
            # Recorders that crash leave size 0 / 0xFFFFFFFF or larger than the file: use what exists.
            avail = len(blob) - body
            data_len = avail if size in (0, 0xFFFFFFFF) or size > avail else size
            if fmt is not None:
                break
        pos = body + size + (size & 1)
        if size == 0xFFFFFFFF:
            break
    if fmt is None:
        raise ValueError("Missing fmt chunk.")
    if data_off < 0:
        raise ValueError("Missing data chunk.")
    return fmt[0], fmt[1], fmt[2], fmt[3], data_off, data_len


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Read PCM 8/16/24/32-bit and IEEE-float 32/64-bit WAV (incl. WAVE_FORMAT_EXTENSIBLE).

    Returns float32 samples shaped (frames, channels) and the sample rate. Read-only: the file is opened
    with mode 'rb' and never modified. Float files may legitimately exceed +/-1.0 (FL float renders);
    non-finite samples are zeroed.
    """
    with open(path, "rb") as fh:
        blob = fh.read()
    tag, channels, sample_rate, bits, off, length = _parse_wav_header(blob)

    if not (1 <= channels <= MAX_CHANNELS):
        raise ValueError(f"Unsupported channel count: {channels}.")
    if not (MIN_SAMPLE_RATE <= sample_rate <= MAX_SAMPLE_RATE):
        raise ValueError(f"Unsupported sample rate {sample_rate} Hz (allowed {MIN_SAMPLE_RATE}..{MAX_SAMPLE_RATE}).")
    width = bits // 8
    if bits % 8 or width == 0:
        raise ValueError(f"Unsupported bit depth: {bits}.")
    frame_bytes = width * channels
    frames = length // frame_bytes
    if frames == 0:
        raise ValueError("WAV file contains no audio frames.")
    raw = blob[off : off + frames * frame_bytes]

    if tag == WAVE_FORMAT_IEEE_FLOAT:
        if width == 4:
            data = np.frombuffer(raw, dtype="<f4").astype(np.float32)
        elif width == 8:
            data = np.frombuffer(raw, dtype="<f8").astype(np.float32)
        else:
            raise ValueError(f"Unsupported float WAV bit depth: {bits}.")
        data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    elif tag == WAVE_FORMAT_PCM:
        if width == 1:
            data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        elif width == 2:
            data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        elif width == 3:
            raw_bytes = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
            signed = (
                raw_bytes[:, 0].astype(np.int32)
                | (raw_bytes[:, 1].astype(np.int32) << 8)
                | (raw_bytes[:, 2].astype(np.int32) << 16)
            )
            signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
            data = signed.astype(np.float32) / 8388608.0
        elif width == 4:
            data = (np.frombuffer(raw, dtype="<i4").astype(np.float64) / 2147483648.0).astype(np.float32)
        else:
            raise ValueError(f"Unsupported PCM bit depth: {bits}.")
    else:
        raise ValueError(f"Unsupported WAV format tag 0x{tag:04X} (only PCM and IEEE float are supported).")

    return data.reshape(-1, channels), sample_rate


def _db(linear: float) -> float:
    return round(float(20.0 * np.log10(max(linear, 1e-9))), 2)


def _compute_bs1770_lufs(audio: np.ndarray, sample_rate: int) -> tuple[float, float]:
    """Compute ITU-R BS.1770-4 Integrated LUFS and max 3s Short-Term LUFS."""
    work = audio.astype(np.float64)
    if sample_rate != 48000:
        gcd = math.gcd(48000, sample_rate)
        up = 48000 // gcd
        down = sample_rate // gcd
        work = signal.resample_poly(work, up, down, axis=0)
    fs = 48000

    weighted = signal.sosfilt(_BS1770_SOS_48K, work, axis=0)
    n_ch = min(weighted.shape[1], 3)
    sq = np.sum(weighted[:, :n_ch] ** 2, axis=1)

    block_len = int(0.4 * fs)
    hop_len = int(0.1 * fs)
    if len(sq) < block_len:
        mean_energy = float(np.mean(sq))
        lufs = round(-0.691 + 10.0 * math.log10(max(mean_energy, 1e-12)), 2)
        return lufs, lufs

    starts = range(0, len(sq) - block_len + 1, hop_len)
    block_means = np.array([float(np.mean(sq[s : s + block_len])) for s in starts], dtype=np.float64)
    block_lufs = -0.691 + 10.0 * np.log10(np.maximum(block_means, 1e-12))

    abs_mask = block_lufs > -70.0
    if not np.any(abs_mask):
        return -120.0, -120.0

    ungated_mean = float(np.mean(block_means[abs_mask]))
    rel_threshold = (-0.691 + 10.0 * math.log10(max(ungated_mean, 1e-12))) - 10.0
    rel_mask = block_lufs > rel_threshold
    gated_mean = float(np.mean(block_means[rel_mask])) if np.any(rel_mask) else ungated_mean
    integrated_lufs = round(-0.691 + 10.0 * math.log10(max(gated_mean, 1e-12)), 2)

    st_len = int(3.0 * fs)
    if len(sq) <= st_len:
        short_term_max = integrated_lufs
    else:
        st_starts = range(0, len(sq) - st_len + 1, hop_len)
        st_means = [float(np.mean(sq[s : s + st_len])) for s in st_starts]
        short_term_max = round(-0.691 + 10.0 * math.log10(max(max(st_means), 1e-12)), 2)

    return integrated_lufs, short_term_max


def _compute_true_peak_dbtp(audio: np.ndarray) -> float:
    """Estimate inter-sample True Peak (dBTP) using 4x polyphase oversampling."""
    oversampled = signal.resample_poly(audio.astype(np.float64), 4, 1, axis=0)
    tp_lin = float(np.max(np.abs(oversampled)))
    return _db(tp_lin)


def _compute_band_balance(mono: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Compute relative spectral energy percentages across 6 mixing bands."""
    if len(mono) < 64:
        return {key: 0.0 for key, _, _, _ in BANDS}

    window = np.hanning(len(mono))
    spectrum = np.abs(np.fft.rfft(mono * window)) ** 2
    freqs = np.fft.rfftfreq(len(mono), d=1.0 / sample_rate)

    band_energy: dict[str, float] = {}
    total = 0.0
    for key, _, low, high in BANDS:
        mask = (freqs >= low) & (freqs < high)
        energy = float(np.sum(spectrum[mask]))
        band_energy[key] = energy
        total += energy

    if total <= 1e-18:
        return {key: 0.0 for key, _, _, _ in BANDS}

    return {key: round((val / total) * 100.0, 2) for key, val in band_energy.items()}


def _stereo_diagnostics(audio: np.ndarray, sample_rate: int) -> dict[str, float | None]:
    """Measure full-band stereo correlation, mono fold-down loss, and sub (<120 Hz) correlation."""
    if audio.shape[1] < 2:
        return {
            "stereo_correlation": None,
            "sub_120hz_correlation": None,
            "mono_fold_loss_db": None,
        }

    left = audio[:, 0].astype(np.float64)
    right = audio[:, 1].astype(np.float64)

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        denom = float(np.sqrt(np.sum(a**2) * np.sum(b**2)))
        return round(float(np.sum(a * b) / denom), 3) if denom > 1e-12 else 1.0

    full_corr = _corr(left, right)

    avg_lr_rms = float(np.sqrt(0.5 * (np.mean(left**2) + np.mean(right**2))))
    mono_rms = float(np.sqrt(np.mean((0.5 * (left + right)) ** 2)))
    mono_loss_db = round(_db(avg_lr_rms) - _db(mono_rms), 2) if avg_lr_rms > 1e-9 else 0.0

    sub_corr: float | None = None
    if sample_rate > 400 and len(left) > 32:
        sos = signal.butter(4, 120.0, btype="lowpass", fs=sample_rate, output="sos")
        sub_l = signal.sosfilt(sos, left)
        sub_r = signal.sosfilt(sos, right)
        sub_corr = _corr(sub_l, sub_r)

    return {
        "stereo_correlation": full_corr,
        "sub_120hz_correlation": sub_corr,
        "mono_fold_loss_db": mono_loss_db,
    }


def _build_coaching(metrics: dict[str, Any], genre: str, mode: str) -> list[dict[str, str]]:
    """Translate raw DSP measurements into exact FL Studio stock plugin actions."""
    tips: list[dict[str, str]] = []
    peak = metrics["peak_dbfs"]
    true_peak = metrics["true_peak_dbtp"]
    lufs = metrics["integrated_lufs"]
    crest = metrics["crest_factor_db"]
    bands = metrics["band_balance_pct"]
    corr = metrics.get("stereo_correlation")
    sub_corr = metrics.get("sub_120hz_correlation")

    if peak < -60.0:
        tips.append(
            {
                "issue": "Track is practically silent",
                "plugin": "Mixer / Input Gain",
                "fl_action": "Verify the mixer track is unmuted, mic/instrument is armed, and input gain is active.",
            }
        )
        return tips

    if metrics["clipped_samples"] > 0 or true_peak > -0.3:
        tips.append(
            {
                "issue": f"Clipping / inter-sample True Peak risk ({true_peak} dBTP, {metrics['clipped_samples']} clipped samples)",
                "plugin": "Fruity Balance / Fruity Limiter",
                "fl_action": "Pull level down 3-6 dB for mix headroom, or set Fruity Limiter CEIL to -1.0 dBTP for mastering.",
            }
        )
    elif mode == "mix" and peak > -3.0:
        tips.append(
            {
                "issue": f"Low mixing headroom (Peak {peak} dBFS)",
                "plugin": "Mixer Faders",
                "fl_action": "Lower all mixer faders evenly until Master peaks near -6.0 dBFS before mastering.",
            }
        )

    if mode == "master":
        if lufs < -16.0:
            tips.append(
                {
                    "issue": f"Master is quiet for streaming ({lufs} LUFS integrated)",
                    "plugin": "Fruity Limiter / Maximus",
                    "fl_action": "Set Limiter CEIL to -1.0 dB and push GAIN until Integrated LUFS reaches -14 to -9 LUFS cleanly.",
                }
            )
        elif lufs > -6.5 and crest < 5.5:
            tips.append(
                {
                    "issue": f"Very loud / squashed master ({lufs} LUFS, Crest {crest} dB)",
                    "plugin": "Fruity Limiter / Maximus",
                    "fl_action": "Back off limiter input gain by 2-3 dB so drums keep punch and avoid harsh distortion on streaming transcoding.",
                }
            )

    if crest < 5.0:
        tips.append(
            {
                "issue": f"Over-compressed dynamics (Crest {crest} dB)",
                "plugin": "Fruity Compressor / Maximus",
                "fl_action": "Lower compressor Ratio or raise Threshold by 3-4 dB so transients breathe.",
            }
        )
    elif crest > 18.0 and mode == "master":
        tips.append(
            {
                "issue": f"Wide dynamic swings for a master (Crest {crest} dB)",
                "plugin": "Fruity Compressor + Maximus",
                "fl_action": "Apply gentle glue compression (Ratio 2:1, Attack 30 ms, 2-3 dB gain reduction) before the limiter.",
            }
        )

    if bands["low_mid"] > 28.0:
        tips.append(
            {
                "issue": f"Muddy low-mids ({bands['low_mid']}% energy in 200-500 Hz)",
                "plugin": "Fruity Parametric EQ 2",
                "fl_action": "Cut -2.5 to -4 dB around 250-350 Hz on pads, vocals, and guitars to clear space.",
            }
        )

    if bands["presence"] > 26.0:
        tips.append(
            {
                "issue": f"Harsh upper-mids ({bands['presence']}% energy in 2-6 kHz)",
                "plugin": "Fruity Parametric EQ 2 / Maximus (De-esser)",
                "fl_action": "Dip -2 to -3 dB around 3-4 kHz on vocals/leads or tame sibilance around 5-7 kHz.",
            }
        )

    if genre in {"trap", "hiphop", "edm", "dubstep"} and (bands["sub"] + bands["bass"]) < 20.0:
        tips.append(
            {
                "issue": f"Light low-end for {genre} ({round(bands['sub'] + bands['bass'], 1)}% sub+bass)",
                "plugin": "Fruity Parametric EQ 2",
                "fl_action": "High-pass non-bass instruments around 90-120 Hz and boost Kick/808 gently (+2 dB) around 55-80 Hz.",
            }
        )

    if corr is not None and corr < 0.15:
        tips.append(
            {
                "issue": f"Phase / mono-compatibility risk (Stereo correlation {corr})",
                "plugin": "Fruity Stereo Shaper / Maximus",
                "fl_action": "Reduce stereo widening plugins and check the mix in Mono on the Master track.",
            }
        )
    elif sub_corr is not None and sub_corr < 0.65:
        tips.append(
            {
                "issue": f"Stereo sub-bass below 120 Hz (Sub correlation {sub_corr})",
                "plugin": "Maximus (Low Band)",
                "fl_action": "Turn Maximus LOW band Stereo Separation knob 100% Merged (Mono) so sub-bass stays tight on club & phone speakers.",
            }
        )

    if not tips:
        tips.append(
            {
                "issue": "Balanced levels, loudness, and spectrum",
                "plugin": "Fruity Limiter (Check only)",
                "fl_action": "Everything sits in a healthy range. Do a quick mono check and export 24-bit WAV with -1.0 dBTP ceiling.",
            }
        )

    return tips


def analyze_wav(file_path: str | Path, genre: str = "general", mode: str = "mix") -> dict[str, Any]:
    """Analyze a WAV file using ITU-R BS.1770 LUFS, 4x True Peak, stereo/sub phase, and spectral bands."""
    path = Path(file_path)
    if not path.exists():
        return {"ok": False, "code": "FILE_NOT_FOUND", "message": f"Audio file not found: {path}"}
    if path.suffix.lower() != ".wav":
        return {"ok": False, "code": "UNSUPPORTED_FORMAT", "message": "Please provide an uncompressed .wav file."}

    try:
        audio, sample_rate = _read_wav(path)
    except Exception as exc:
        return {"ok": False, "code": "WAV_READ_ERROR", "message": f"Could not decode WAV: {exc}"}

    channels = audio.shape[1]
    duration_sec = round(audio.shape[0] / sample_rate, 2)
    mono = np.mean(audio, axis=1)

    peak_lin = float(np.max(np.abs(audio)))
    rms_lin = float(np.sqrt(np.mean(audio**2)))
    clipped = int(np.sum(np.abs(audio) >= 0.999))
    dc_offset = round(float(np.mean(mono)), 5)

    peak_db = _db(peak_lin)
    rms_db = _db(rms_lin)
    crest_db = round(peak_db - rms_db, 2)
    true_peak_dbtp = _compute_true_peak_dbtp(audio)
    integrated_lufs, short_term_max_lufs = _compute_bs1770_lufs(audio, sample_rate)
    stereo_info = _stereo_diagnostics(audio, sample_rate)
    bands = _compute_band_balance(mono, sample_rate)

    metrics = {
        "file": path.name,
        "sample_rate": sample_rate,
        "channels": channels,
        "duration_sec": duration_sec,
        "peak_dbfs": peak_db,
        "true_peak_dbtp": true_peak_dbtp,
        "rms_dbfs": rms_db,
        "integrated_lufs": integrated_lufs,
        "short_term_max_lufs": short_term_max_lufs,
        "crest_factor_db": crest_db,
        "clipped_samples": clipped,
        "dc_offset": dc_offset,
        **stereo_info,
        "band_balance_pct": bands,
    }

    return {
        "ok": True,
        "genre": genre,
        "mode": mode,
        "metrics": metrics,
        "coaching": _build_coaching(metrics, genre.lower(), mode.lower()),
    }


PLATFORM_TARGETS: dict[str, dict[str, float | str]] = {
    "spotify": {"target_lufs": -14.0, "max_true_peak": -1.0, "note": "Ogg/AAC normalizes to -14 LUFS; leaves loud mixes quieter."},
    "apple_music": {"target_lufs": -16.0, "max_true_peak": -1.0, "note": "Sound Check targets -16 LUFS with -1.0 dBTP codec headroom."},
    "youtube": {"target_lufs": -14.0, "max_true_peak": -1.0, "note": "Opus/AAC turns down tracks louder than -14 LUFS; rarely boosts."},
    "tiktok_reels": {"target_lufs": -12.0, "max_true_peak": -1.0, "note": "Phone speakers need clear 150 Hz-4 kHz midrange & bass harmonics."},
    "club_dj_wav": {"target_lufs": -8.5, "max_true_peak": -1.0, "note": "Club PAs sum sub-bass to mono and penalize phase-canceled lows."},
    "broadcast_ebu_r128": {"target_lufs": -23.0, "max_true_peak": -1.0, "note": "Broadcast standard -23 LUFS (+/-0.5 LU), -1.0 dBTP max."},
}


def check_distribution_readiness(
    file_path: str | Path,
    platform: str = "all",
    genre: str = "general",
) -> dict[str, Any]:
    """Evaluate how a rendered WAV translates across streaming, social video, phone speakers, and clubs."""
    analysis = analyze_wav(file_path, genre=genre, mode="master")
    if not analysis.get("ok"):
        return analysis

    m = analysis["metrics"]
    lufs = m["integrated_lufs"]
    tp = m["true_peak_dbtp"]
    bands = m["band_balance_pct"]
    sub_corr = m.get("sub_120hz_correlation")
    mono_loss = m.get("mono_fold_loss_db")

    req = platform.strip().lower()
    if req != "all" and req not in PLATFORM_TARGETS:
        return {
            "ok": False,
            "code": "INVALID_PLATFORM",
            "message": f"Unknown platform '{platform}'. Choose 'all' or one of: {', '.join(PLATFORM_TARGETS.keys())}",
        }

    targets = PLATFORM_TARGETS if req == "all" else {req: PLATFORM_TARGETS[req]}
    platform_report: dict[str, dict[str, Any]] = {}
    for name, spec in targets.items():
        target_lufs = float(spec["target_lufs"])
        max_tp = float(spec["max_true_peak"])
        gain_adj = round(target_lufs - lufs, 2)
        tp_pass = tp <= max_tp
        # Check if platform turn-up would push true peak above ceiling
        projected_tp = round(tp + max(0.0, gain_adj), 2) if name == "apple_music" else tp
        platform_report[name] = {
            "gain_adjustment_db": gain_adj,
            "true_peak_pass": tp_pass,
            "projected_true_peak_dbtp": projected_tp,
            "status": "ready" if tp_pass and abs(gain_adj) <= 7.0 else "adjust",
            "note": spec["note"],
        }

    translation_checks: list[str] = []
    if tp > -1.0:
        translation_checks.append(
            f"True Peak ({tp} dBTP) exceeds -1.0 dBTP: set Fruity Limiter CEIL to -1.0 dBTP to avoid MP3/AAC/Opus distortion."
        )
    if bands["sub"] > 22.0 and bands["bass"] < 14.0:
        translation_checks.append(
            "Sub-heavy (<60 Hz) with weak upper-bass (60-200 Hz): add subtle WaveShaper/Blood Overdrive harmonics so phones & laptops still hear the bass."
        )
    if sub_corr is not None and sub_corr < 0.7:
        translation_checks.append(
            f"Sub <120 Hz stereo correlation ({sub_corr}) is wide: turn Maximus LOW Stereo Separation 100% Merged (Mono) for clubs & phones."
        )
    if mono_loss is not None and mono_loss > 3.0:
        translation_checks.append(
            f"Mono fold-down loses {mono_loss} dB: reduce stereo wideners so AirPods/mono speakers stay full."
        )
    if bands["mid"] + bands["presence"] < 25.0:
        translation_checks.append(
            "Weak 500 Hz-6 kHz midrange: vocal/snare may sound scooped on laptop and phone speakers."
        )
    if not translation_checks:
        translation_checks.append("Strong cross-system translation: safe True Peak, mono-friendly bass, and balanced midrange.")

    return {
        "ok": True,
        "summary": {
            "integrated_lufs": lufs,
            "true_peak_dbtp": tp,
            "crest_factor_db": m["crest_factor_db"],
            "mono_fold_loss_db": mono_loss,
            "sub_120hz_correlation": sub_corr,
        },
        "platforms": platform_report,
        "translation_checks": translation_checks,
        "coaching": analysis["coaching"],
    }


