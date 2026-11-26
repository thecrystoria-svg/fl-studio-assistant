"""Deterministic physics of sound in air, room acoustics, phase/comb filtering, and digital audio math."""

from __future__ import annotations

import math
from typing import Any


def speed_of_sound_ms(temp_c: float = 20.0) -> float:
    """Speed of sound in dry air (m/s) at temperature T in Celsius."""
    temp_k = max(100.0, 273.15 + float(temp_c))
    return round(331.3 * math.sqrt(temp_k / 273.15), 2)


def wave_and_boundary_math(freq_hz: float, temp_c: float = 20.0) -> dict[str, Any]:
    """Calculate wavelength, half-wave, quarter-wave SBIR null distance, and absorber depth."""
    if freq_hz <= 0:
        return {"ok": False, "code": "INVALID_FREQ", "message": "Frequency must be > 0 Hz."}
    c = speed_of_sound_ms(temp_c)
    wavelength_m = c / freq_hz
    quarter_m = wavelength_m / 4.0
    half_m = wavelength_m / 2.0
    return {
        "ok": True,
        "freq_hz": round(freq_hz, 2),
        "temp_c": temp_c,
        "speed_of_sound_m_s": c,
        "wavelength_m": round(wavelength_m, 4),
        "half_wave_m": round(half_m, 4),
        "quarter_wave_sbir_null_m": round(quarter_m, 4),
        "quarter_wave_sbir_null_cm": round(quarter_m * 100.0, 1),
        "recommended_porous_absorber_cm": round(min(60.0, max(5.0, quarter_m * 100.0 * 0.5)), 1),
        "physics_note": (
            f"At {freq_hz:.1f} Hz in {temp_c}°C air (c={c} m/s), placing a speaker or mic "
            f"{quarter_m * 100:.1f} cm from a hard wall causes a 180° out-of-phase boundary null (SBIR). "
            f"A porous absorber works best around {quarter_m * 100:.1f} cm from the wall (or half that thickness with an air gap)."
        ),
    }


def room_modes(
    length_m: float,
    width_m: float,
    height_m: float,
    temp_c: float = 20.0,
    max_order: int = 3,
    max_freq_hz: float = 300.0,
) -> dict[str, Any]:
    """Calculate axial, tangential, and oblique room standing-wave modes plus problem clusters."""
    dims = (length_m, width_m, height_m)
    if any(d <= 0.5 for d in dims):
        return {
            "ok": False,
            "code": "INVALID_DIMENSIONS",
            "message": "Room length, width, and height must each be > 0.5 meters.",
        }

    c = speed_of_sound_ms(temp_c)
    volume_m3 = round(length_m * width_m * height_m, 2)
    modes: list[dict[str, Any]] = []

    for nx in range(max_order + 1):
        for ny in range(max_order + 1):
            for nz in range(max_order + 1):
                active = (nx > 0) + (ny > 0) + (nz > 0)
                if active == 0:
                    continue
                freq = (c / 2.0) * math.sqrt((nx / length_m) ** 2 + (ny / width_m) ** 2 + (nz / height_m) ** 2)
                if freq > max_freq_hz:
                    continue
                kind = {1: "axial", 2: "tangential", 3: "oblique"}[active]
                modes.append(
                    {
                        "freq_hz": round(freq, 2),
                        "indices": [nx, ny, nz],
                        "type": kind,
                    }
                )

    modes.sort(key=lambda m: m["freq_hz"])

    # Detect dangerous axial/modal clusters (modes within 4 Hz of each other)
    clusters: list[dict[str, Any]] = []
    for i in range(len(modes) - 1):
        gap = modes[i + 1]["freq_hz"] - modes[i]["freq_hz"]
        if gap <= 4.0 and (modes[i]["type"] == "axial" or modes[i + 1]["type"] == "axial"):
            clusters.append(
                {
                    "center_hz": round((modes[i]["freq_hz"] + modes[i + 1]["freq_hz"]) / 2.0, 1),
                    "gap_hz": round(gap, 2),
                    "modes": [modes[i], modes[i + 1]],
                }
            )

    # Approximate Schroeder frequency for a small treated vs untreated bedroom studio
    schroeder_treated_hz = round(2000.0 * math.sqrt(0.35 / volume_m3), 1)
    schroeder_untreated_hz = round(2000.0 * math.sqrt(0.8 / volume_m3), 1)

    return {
        "ok": True,
        "dimensions_m": {"length": length_m, "width": width_m, "height": height_m},
        "volume_m3": volume_m3,
        "speed_of_sound_m_s": c,
        "schroeder_hz_estimate": {
            "treated_rt60_0_35s": schroeder_treated_hz,
            "untreated_rt60_0_80s": schroeder_untreated_hz,
        },
        "axial_modes": [m for m in modes if m["type"] == "axial"],
        "all_modes_count": len(modes),
        "modal_clusters": clusters[:10],
        "advice": [
            "Axial modes carry the highest energy; treat room corners floor-to-ceiling with broadband bass traps.",
            f"Below ~{schroeder_treated_hz} Hz, room geometry dominates over diffusion; verify sub/bass decisions on open-back or studio headphones.",
            "Set listening position near ~38% of room length from the front wall to avoid the strongest primary axial nulls.",
        ],
    }


def comb_filter_and_phase(
    delay_ms: float | None = None,
    path_diff_m: float | None = None,
    temp_c: float = 20.0,
) -> dict[str, Any]:
    """Calculate comb-filter notch/peak frequencies from arrival time delay or path difference."""
    c = speed_of_sound_ms(temp_c)
    if delay_ms is None and path_diff_m is None:
        return {"ok": False, "code": "MISSING_INPUT", "message": "Provide delay_ms or path_diff_m."}
    if delay_ms is None and path_diff_m is not None:
        if path_diff_m <= 0:
            return {"ok": False, "code": "INVALID_DISTANCE", "message": "path_diff_m must be > 0."}
        delay_ms = (path_diff_m / c) * 1000.0
    elif delay_ms is not None and delay_ms <= 0:
        return {"ok": False, "code": "INVALID_DELAY", "message": "delay_ms must be > 0."}

    assert delay_ms is not None
    dt_sec = delay_ms / 1000.0
    derived_path_m = dt_sec * c
    notches = [round((2 * k + 1) / (2.0 * dt_sec), 1) for k in range(5)]
    peaks = [round(k / dt_sec, 1) for k in range(1, 5)]

    if delay_ms < 5.0:
        psychoacoustic = "Severe comb filtering / hollow flanging risk if summed to mono."
    elif delay_ms <= 35.0:
        psychoacoustic = "Haas / Precedence zone (5-35 ms): perceived as stereo width or early reflection, check mono sum for hollowness."
    else:
        psychoacoustic = "Distinct echo (>35-50 ms): perceived as separate slap/delay rather than tonal comb filtering."

    return {
        "ok": True,
        "delay_ms": round(delay_ms, 3),
        "path_diff_m": round(derived_path_m, 4),
        "first_5_cancellation_notches_hz": notches,
        "first_4_constructive_peaks_hz": peaks,
        "psychoacoustic_zone": psychoacoustic,
    }


def digital_audio_math(
    sample_rate: int = 44100,
    bit_depth: int = 24,
    buffer_samples: int = 256,
) -> dict[str, Any]:
    """Compute Nyquist limit, PCM quantization dynamic range, and buffer latency."""
    if sample_rate <= 0 or bit_depth <= 0 or buffer_samples <= 0:
        return {"ok": False, "code": "INVALID_PARAMS", "message": "sample_rate, bit_depth, and buffer_samples must be > 0."}

    nyquist_hz = sample_rate / 2.0
    dynamic_range_db = round(6.02 * bit_depth + 1.76, 2)
    one_way_ms = round((buffer_samples / sample_rate) * 1000.0, 2)
    # Typical USB/ASIO round-trip includes input + output buffers + ~1-2 ms converter/USB overhead
    round_trip_est_ms = round(one_way_ms * 2.0 + 1.5, 2)

    if round_trip_est_ms <= 10.0:
        monitoring_feel = "Tight (<10 ms round-trip): great for live vocal and instrument tracking."
    elif round_trip_est_ms <= 18.0:
        monitoring_feel = "Moderate (10-18 ms): usable for synths/keys, slight slap sensation for live singers."
    else:
        monitoring_feel = "High latency (>18 ms): great for CPU-heavy mixing/mastering, switch to 64-128 samples or direct monitoring for tracking."

    return {
        "ok": True,
        "sample_rate_hz": sample_rate,
        "nyquist_limit_hz": nyquist_hz,
        "bit_depth": bit_depth,
        "theoretical_snr_db": dynamic_range_db,
        "buffer_samples": buffer_samples,
        "one_way_buffer_ms": one_way_ms,
        "estimated_round_trip_ms": round_trip_est_ms,
        "monitoring_feel": monitoring_feel,
    }


def bpm_timing_grid(bpm: float) -> dict[str, Any]:
    """Convert song BPM into musical note lengths in ms for Reverb pre-delay, Delay, and Compression."""
    if not (20.0 <= bpm <= 400.0):
        return {"ok": False, "code": "INVALID_BPM", "message": "BPM must be between 20 and 400."}

    quarter_ms = 60000.0 / bpm
    grid = {
        "1_bar_4_4_ms": round(quarter_ms * 4.0, 2),
        "1_2_note_ms": round(quarter_ms * 2.0, 2),
        "1_4_note_ms": round(quarter_ms, 2),
        "1_8_note_ms": round(quarter_ms / 2.0, 2),
        "1_16_note_ms": round(quarter_ms / 4.0, 2),
        "1_32_note_ms": round(quarter_ms / 8.0, 2),
        "1_64_note_ms": round(quarter_ms / 16.0, 2),
        "dotted_1_8_ms": round((quarter_ms / 2.0) * 1.5, 2),
        "triplet_1_8_ms": round((quarter_ms / 2.0) * (2.0 / 3.0), 2),
    }
    return {
        "ok": True,
        "bpm": bpm,
        "grid_ms": grid,
        "fl_studio_tips": {
            "vocal_reverb_predelay_ms": f"{grid['1_64_note_ms']} - {grid['1_32_note_ms']} ms (keeps consonant transients dry before reverb blooms)",
            "slap_delay_ms": f"{grid['1_16_note_ms']} ms (or {grid['1_8_note_ms']} ms for rhythmic throw)",
            "compressor_release_groove_ms": f"{grid['1_8_note_ms']} - {grid['1_4_note_ms']} ms so gain recovers on the beat",
            "sidechain_pumping_release_ms": f"{grid['1_16_note_ms']} - {grid['1_8_note_ms']} ms",
        },
    }


def mic_placement_physics(distance_cm: float, polar_pattern: str = "cardioid") -> dict[str, Any]:
    """Model free-field inverse-square SPL shift, proximity effect, and polar rejection angle."""
    if distance_cm <= 0:
        return {"ok": False, "code": "INVALID_DISTANCE", "message": "Mic distance must be > 0 cm."}

    ref_cm = 20.0
    spl_change_vs_20cm_db = round(20.0 * math.log10(ref_cm / distance_cm), 2)
    pattern = polar_pattern.lower().strip()
    null_angles = {
        "cardioid": "180° (directly behind the mic; point the rear at monitors/fan noise)",
        "supercardioid": "126° (rear-sides; note small rear pickup lobe at 180°)",
        "hypercardioid": "110° (rear-sides; larger rear lobe at 180°)",
        "figure8": "90° and 270° (sides are virtually silent — ideal for vocal + guitar isolation)",
        "omni": "None (360° pickup, zero proximity effect, lowest plosive sensitivity)",
    }

    if pattern == "omni":
        proximity_risk = "None: omnidirectional pressure transducers do not exhibit proximity bass boost."
    elif distance_cm < 10.0:
        proximity_risk = "Strong proximity boost (+6 to +12 dB below 200 Hz) & high plosive risk. Use a pop filter 10-15 cm out and HPF ~80-100 Hz."
    elif distance_cm <= 25.0:
        proximity_risk = "Balanced intimacy with mild low-end warmth. Standard lead vocal zone (15-22 cm with pop shield)."
    else:
        proximity_risk = "Minimal proximity boost; more room acoustics/reverb captured relative to direct voice."

    return {
        "ok": True,
        "distance_cm": distance_cm,
        "polar_pattern": pattern,
        "spl_diff_vs_20cm_db": spl_change_vs_20cm_db,
        "null_rejection_angle": null_angles.get(pattern, null_angles["cardioid"]),
        "proximity_and_room_note": proximity_risk,
    }
