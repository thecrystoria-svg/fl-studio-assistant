"""Universal low-token MCP Server (stdio, streamable-http, sse) for Claude, Antigravity & any AI."""

from __future__ import annotations

import argparse
import json

try:
    from mcp.server.mcpserver import MCPServer
except ImportError:  # Fallback for mcp<2
    from mcp.server.fastmcp import FastMCP as MCPServer

from .acoustics import (
    bpm_timing_grid,
    comb_filter_and_phase,
    digital_audio_math,
    mic_placement_physics,
    room_modes,
    wave_and_boundary_math,
)
from .analyzer import analyze_wav, check_distribution_readiness
from .coach import coach_take, estimate_bpm_and_meter, extract_vocal_melody_and_key
from .escalation import build_escalation_packet
from .live_audio import loopback_status
from .midi_builder import NoteStreamer, drum_pattern_events, melody, parse_step_pattern, progression, write_midi
from .pitcherd import DaemonProxy
from .plugin_maps import SemanticPluginController, map_summary
from .connectors import get_connector_configs, install_ai_clients
from .doctor import run_doctor, studio_brief
from .installer import install_fl_script
from .knowledge import get_topic, list_topics, search_knowledge
from .realtime import RealtimeStudioAssistant
from .safety import FL_SAFETY_POLICY_TEXT, get_safety_policy
from .win_audio_midi import test_microphone_signal

mcp = MCPServer("fl-studio-assistant", instructions=FL_SAFETY_POLICY_TEXT)
_bridge = DaemonProxy()  # thin client of pitcherd (single MIDI owner); lazy, so import has no side effects
_realtime = RealtimeStudioAssistant(_bridge)
_watcher: object | None = None


def _compact(res: dict, drop: tuple[str, ...] = ("bar_stats", "worst", "late_notes", "early_notes")) -> dict:
    """Low-token outputs: strip bulky diagnostic lists from nested results."""
    if not isinstance(res, dict):
        return res
    return {k: (_compact(v, drop) if isinstance(v, dict) else v) for k, v in res.items() if k not in drop}


@mcp.tool()
def get_fl_safety_policy() -> dict:
    """Return active read-only restriction preventing writes to any FL Studio files or folders."""
    return get_safety_policy()


@mcp.tool()
def get_studio_brief() -> dict:
    """Low-token status: FL Studio, script, virtual MIDI, ASIO, inputs, and top fix."""
    return studio_brief()


@mcp.tool()
def check_fl_setup() -> dict:
    """Full diagnostics for FL Studio, ASIO drivers, audio devices, and virtual MIDI."""
    return run_doctor()


@mcp.tool()
def install_fl_controller_script() -> dict:
    """Copy device_FLAssistant.py into FL Studio Hardware folder."""
    return install_fl_script()


@mcp.tool()
def test_microphone(device_id: int = 0, duration_sec: float = 1.2) -> dict:
    """Record a short live mic sample and report dBFS peak, clipping, and advice."""
    return test_microphone_signal(device_id=device_id, duration_sec=duration_sec)


@mcp.tool()
def fl_transport(action: str, enabled: bool = True, value: float | None = None, confirm: bool = False) -> dict:
    """FL transport: play, stop, record, undo, save, metronome, count_in, loop_mode, song_pos, pattern_jump, ping.
    record (enabled), undo and save need confirm=true, only after the user explicitly agrees."""
    return _bridge.transport_action(action, enabled=enabled, value=value, confirmed=confirm)


@mcp.tool()
def fl_mixer(track: int, action: str, value: float = 1.0, dest_track: int | None = None) -> dict:
    """FL mixer (0-125): select, arm, mute, solo, volume (0..1), pan (-1..1), route_to."""
    return _bridge.mixer_action(track, action, value, dest_track=dest_track)


@mcp.tool()
def fl_channel(channel: int, action: str, value: float = 1.0) -> dict:
    """FL Channel Rack (0-125): select, mute, solo, volume (0..1), pan (-1..1)."""
    return _bridge.channel_action(channel, action, value)


@mcp.tool()
def fl_plugin_param(track_or_channel: int, slot: int, param_idx: int, value: float, target: str = "mixer") -> dict:
    """Set parameter (0..1) on loaded FL plugin (target='mixer' slot 0..9, or target='channel')."""
    return _bridge.set_plugin_param(track_or_channel, slot, param_idx, value, target=target)


@mcp.tool()
def realtime_command(utterance: str) -> dict:
    """Run a natural studio command locally (0 LLM tokens) and get proactive next step."""
    return _realtime.handle_utterance(utterance)


@mcp.tool()
def analyze_audio_file(file_path: str, genre: str = "general", mode: str = "mix") -> dict:
    """Measure LUFS, 4x True Peak, sub-mono phase, 6 bands, and FL stock plugin fixes."""
    return analyze_wav(file_path, genre=genre, mode=mode)


@mcp.tool()
def check_distribution(file_path: str, platform: str = "all", genre: str = "general") -> dict:
    """Verify how a WAV translates across Spotify, Apple, YouTube, TikTok, clubs, and phones."""
    return check_distribution_readiness(file_path, platform=platform, genre=genre)


@mcp.tool()
def calc_wave_and_sbir(freq_hz: float, temp_c: float = 20.0) -> dict:
    """Air speed, wavelength, SBIR quarter-wave boundary null distance, and trap depth."""
    return wave_and_boundary_math(freq_hz=freq_hz, temp_c=temp_c)


@mcp.tool()
def calc_room_modes(length_m: float, width_m: float, height_m: float, temp_c: float = 20.0) -> dict:
    """Room axial/tangential/oblique modes, modal clusters, and Schroeder frequency."""
    return room_modes(length_m=length_m, width_m=width_m, height_m=height_m, temp_c=temp_c)


@mcp.tool()
def calc_comb_filter(delay_ms: float | None = None, path_diff_m: float | None = None, temp_c: float = 20.0) -> dict:
    """Comb-filter notch frequencies and Haas zone from delay ms or path diff."""
    return comb_filter_and_phase(delay_ms=delay_ms, path_diff_m=path_diff_m, temp_c=temp_c)


@mcp.tool()
def calc_digital_audio_latency(sample_rate: int = 44100, bit_depth: int = 24, buffer_samples: int = 256) -> dict:
    """Nyquist limit, PCM SNR, and round-trip ASIO buffer latency."""
    return digital_audio_math(sample_rate=sample_rate, bit_depth=bit_depth, buffer_samples=buffer_samples)


@mcp.tool()
def calc_bpm_timing(bpm: float) -> dict:
    """BPM-to-ms grid for FL Reverb pre-delay, Delay 3, and Compressor release."""
    return bpm_timing_grid(bpm=bpm)


@mcp.tool()
def calc_mic_physics(distance_cm: float, polar_pattern: str = "cardioid") -> dict:
    """Inverse-square SPL shift, proximity boost, and polar rejection null angle."""
    return mic_placement_physics(distance_cm=distance_cm, polar_pattern=polar_pattern)


@mcp.tool()
def list_audio_skills() -> list[dict[str, str]]:
    """List all skill modules (FL, physics, instruments, DJ, theory, mixing, mastering, distribution)."""
    return list_topics()


@mcp.tool()
def get_audio_skill(topic: str, compact: bool = True) -> dict:
    """Get skill guidance (compact=True saves tokens)."""
    return get_topic(topic, compact=compact)


@mcp.tool()
def search_audio_skills(query: str, limit: int = 4) -> dict:
    """Search concise FL, instrument, DJ, plugin, physics, and fix-matrix tips."""
    return search_knowledge(query, limit=limit, compact=True)


@mcp.tool()
def get_ai_connection_configs() -> dict:
    """Return MCP stdio/HTTP, OpenAPI, and CLI connection configs."""
    return get_connector_configs()


@mcp.tool()
def connect_claude_and_antigravity(apply: bool = False) -> dict:
    """Check or register this server in Antigravity, Claude Desktop, and Claude Code configs."""
    return install_ai_clients(apply=apply)


@mcp.tool()
def fl_state() -> dict:
    """Live FL state from SysEx telemetry: playing, recording, tempo, meter, track, pattern, peak, link RTT."""
    return _bridge.get_state()


@mcp.tool()
def fl_replay() -> dict:
    """Jump to the song start and play (song position 0 + play) in one atomic command."""
    return _realtime.handle_utterance("replay")


@mcp.tool()
def fl_plugin_maps() -> dict:
    """Semantic parameter names for EQ2, Fruity Limiter, Maximus, Reeverb 2, WaveShaper."""
    return {"ok": True, "plugins": map_summary()}


@mcp.tool()
def fl_discover_plugin(index: int, slot: int = 0, target: str = "mixer") -> dict:
    """Read plugin name + parameter names from a mixer slot (0-9) or channel generator; caches the map."""
    return SemanticPluginController(_bridge).discover(target, index, slot)


@mcp.tool()
def fl_set_plugin_semantic(index: int, slot: int, plugin: str, param: str, value: float, target: str = "mixer") -> dict:
    """Set a named plugin parameter in natural units, e.g. plugin='Fruity Parametric EQ 2', param='band2_gain', value=-3."""
    return SemanticPluginController(_bridge).set(target, index, slot, plugin, param, value)


@mcp.tool()
def fl_drum_pattern(channel: int, pattern: str, pattern_number: int = 0) -> dict:
    """Write a step pattern to a Channel Rack channel: 'X' accent, 'x' hit, 'o' ghost, '.' rest (1-64 steps)."""
    try:
        _, bits, vels = parse_step_pattern(pattern)
    except ValueError as exc:
        return {"ok": False, "code": "INVALID_VALUE", "message": str(exc)}
    return _bridge.set_grid(channel, bits, vels, pattern_number)


@mcp.tool()
def fl_play_notes(melody_spec: str = "", chords: str = "", bpm: float = 120.0, channel: int = 1, beats_per_chord: float = 4.0) -> dict:
    """Audition notes live into the selected FL channel. melody_spec 'C4:1 E4:0.5 r:0.5 G4:2' or chords 'C G Am F'."""
    try:
        events = progression(chords, beats_per_chord, channel=channel) if chords else melody(melody_spec, channel=channel)
        return NoteStreamer(_bridge.send_short_raw, bpm).play(events)
    except ValueError as exc:
        return {"ok": False, "code": "INVALID_VALUE", "message": str(exc)}


@mcp.tool()
def export_midi(filename: str, tracks: list[dict], bpm: float = 120.0, meter: str = "4/4") -> dict:
    """Write a multi-track .mid to the safe export folder. tracks: [{name, channel, melody|chords|drums, beats_per_chord, bars}]."""
    try:
        built = []
        for t in tracks[:16]:
            ch = int(t.get("channel", 1))
            if t.get("drums"):
                ev = drum_pattern_events(t["drums"], bars=int(t.get("bars", 1)), channel=ch)
            elif t.get("chords"):
                ev = progression(t["chords"], float(t.get("beats_per_chord", 4)), int(t.get("octave", 4)), channel=ch)
            else:
                ev = melody(str(t.get("melody", "")), channel=ch)
            built.append({"name": t.get("name", "Track"), "events": ev})
    except (ValueError, TypeError) as exc:
        return {"ok": False, "code": "INVALID_VALUE", "message": str(exc)}
    return write_midi(filename, built, bpm, meter)


@mcp.tool()
def coach_vocal_take(file_path: str, bpm: float | None = None, meter: str = "4/4", grid: str = "auto", key: str | None = None) -> dict:
    """Singing coach on a WAV: latency offset vs rushing/dragging bars, pitch cents, and the best fix."""
    return _compact(coach_take(file_path, bpm=bpm, meter=meter, grid=grid, key=key))


@mcp.tool()
def extract_melody(file_path: str, bpm: float | None = None, meter: str = "4/4", quantize: str = "1/16") -> dict:
    """Sung melody -> quantized notes + key/scale + diatonic chords for Piano/Strings/Vocal-Harmony parts."""
    return extract_vocal_melody_and_key(file_path, bpm=bpm, meter=meter, quantize=quantize)


@mcp.tool()
def estimate_tempo_meter(file_path: str) -> dict:
    """Top-2 BPM + meter guesses (4/4, 3/4, 6/8, 12/8, 5/4, 7/8) from an a-cappella or rhythmic WAV."""
    return estimate_bpm_and_meter(file_path)


@mcp.tool()
def live_meter_status() -> dict:
    """Whether WASAPI loopback live metering is available (optional pyaudiowpatch) and why not."""
    return loopback_status()


@mcp.tool()
def watch_recorded_takes(folder: str = "", latest: int = 5) -> dict:
    """Start (once) the read-only watcher on FL's Audio\\Recorded folder and return the latest analysed takes."""
    global _watcher
    from pathlib import Path

    from .take_watcher import TakeWatcher, default_recorded_dir

    if _watcher is None:
        f = Path(folder) if folder else default_recorded_dir()
        if f is None or not f.is_dir():
            return {"ok": False, "code": "FOLDER_NOT_FOUND", "message": "Pass the FL Audio\\Recorded folder path."}
        _watcher = TakeWatcher(f)
        started = _watcher.start()
        if not started.get("ok"):
            return started
    return {"ok": True, "takes": _watcher.latest(max(1, min(20, latest)))}  # type: ignore[attr-defined]


@mcp.tool()
def escalation_packet(text: str) -> dict:
    """Compact (<=300 token) context packet for questions the local router can't answer."""
    return build_escalation_packet(text, state=_realtime._live_state())


@mcp.resource("fl://state", mime_type="application/json")
def resource_state() -> str:
    return json.dumps(_bridge.get_state(), separators=(",", ":"))


@mcp.resource("fl://brief", mime_type="application/json")
def resource_brief() -> str:
    return json.dumps(studio_brief(), indent=2)


@mcp.resource("fl://safety-policy", mime_type="application/json")
def resource_safety_policy() -> str:
    return json.dumps(get_safety_policy(), indent=2)


@mcp.resource("fl://knowledge/index", mime_type="application/json")
def resource_knowledge_index() -> str:
    return json.dumps(list_topics(), indent=2)


@mcp.resource("fl://knowledge/{topic}", mime_type="application/json")
def resource_knowledge_topic(topic: str) -> str:
    return json.dumps(get_topic(topic, compact=True), indent=2)


@mcp.prompt()
def studio_recording_session(mic_type: str = "condenser", track: int = 1) -> str:
    """Low-token workflow to verify drivers, check mic, arm FL Studio, and record safely."""
    return (
        f"Help record on FL Mixer Track {track} ({mic_type} mic). "
        "Call `get_studio_brief`, then `test_microphone`, `calc_digital_audio_latency`, "
        f"`fl_mixer({track}, 'arm', 1)`, and `fl_transport`."
    )


@mcp.prompt()
def mix_master_and_distribute(wav_path: str, genre: str = "general", bpm: float = 120.0) -> str:
    """Full mix, master, and multi-platform translation workflow for any exported WAV."""
    return (
        f"Coach producer on `{wav_path}` (genre={genre}, BPM={bpm}). "
        f"Run `check_distribution('{wav_path}', platform='all', genre='{genre}')` and `calc_bpm_timing({bpm})`, "
        "then pull targeted fixes via `search_audio_skills` without dumping unnecessary prose."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="FL Studio AI Assistant MCP Server")
    parser.add_argument("--transport", choices=["stdio", "streamable-http", "sse"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.run(transport=args.transport, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
