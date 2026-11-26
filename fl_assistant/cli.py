"""JSON CLI so any terminal-capable AI agent or script can use all FL Studio Assistant tools."""

from __future__ import annotations

import argparse
import json
from typing import Any

from .acoustics import (
    bpm_timing_grid,
    comb_filter_and_phase,
    digital_audio_math,
    mic_placement_physics,
    room_modes,
    wave_and_boundary_math,
)
from .analyzer import analyze_wav, check_distribution_readiness
from .pitcherd import DaemonProxy
from .connectors import get_connector_configs, install_ai_clients
from .doctor import run_doctor, studio_brief
from .installer import install_fl_script
from .knowledge import get_topic, list_topics, search_knowledge
from .realtime import RealtimeStudioAssistant
from .safety import get_safety_policy
from .win_audio_midi import test_microphone_signal


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m fl_assistant.cli", description="FL Studio AI Assistant CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("brief", help="Low-token live readiness summary")
    sub.add_parser("safety-policy", help="Show active FL Studio file non-modification restriction")
    sub.add_parser("doctor", help="Full FL Studio, ASIO, MIDI, and audio diagnostics")
    sub.add_parser("connectors", help="Show connection configs for MCP, OpenAPI, and CLI agents")
    sub.add_parser("install-script", help="Install device_FLAssistant.py into FL Studio Hardware folder")

    cai = sub.add_parser("connect-ai", help="Register this assistant in Antigravity, Claude Desktop, and Claude Code")
    cai.add_argument("--apply", action="store_true", help="Write changes (default is dry-run check)")

    talk = sub.add_parser("talk", help="Zero-token realtime natural command + proactive suggestion")
    talk.add_argument("utterance")

    mic = sub.add_parser("mic-test", help="Record and inspect live mic level")
    mic.add_argument("--device-id", type=int, default=0)
    mic.add_argument("--duration", type=float, default=1.2)

    tr = sub.add_parser("transport", help="Control FL Studio transport")
    tr.add_argument("action")
    tr.add_argument("--disable", action="store_true")
    tr.add_argument("--confirm", action="store_true", help="Required for record (on), undo and save")
    tr.add_argument("--value", type=float, default=None)

    mx = sub.add_parser("mixer", help="Control FL Studio mixer track")
    mx.add_argument("track", type=int)
    mx.add_argument("action")
    mx.add_argument("--value", type=float, default=1.0)
    mx.add_argument("--dest-track", type=int, default=None)

    ch = sub.add_parser("channel", help="Control FL Studio Channel Rack item")
    ch.add_argument("channel", type=int)
    ch.add_argument("action")
    ch.add_argument("--value", type=float, default=1.0)

    an = sub.add_parser("analyze", help="Analyze a .wav file for LUFS, True Peak, bands, and FL fixes")
    an.add_argument("file_path")
    an.add_argument("--genre", default="general")
    an.add_argument("--mode", default="mix", choices=["mix", "master"])

    dist = sub.add_parser("distribute", help="Check WAV translation for Spotify, Apple, YouTube, TikTok, clubs, phones")
    dist.add_argument("file_path")
    dist.add_argument("--platform", default="all")
    dist.add_argument("--genre", default="general")

    ac = sub.add_parser("acoustics", help="Sound & air physics calculators")
    ac_sub = ac.add_subparsers(dest="ac_cmd", required=True)
    w = ac_sub.add_parser("wave")
    w.add_argument("freq_hz", type=float)
    w.add_argument("--temp-c", type=float, default=20.0)
    rm = ac_sub.add_parser("room-modes")
    rm.add_argument("length_m", type=float)
    rm.add_argument("width_m", type=float)
    rm.add_argument("height_m", type=float)
    rm.add_argument("--temp-c", type=float, default=20.0)
    cb = ac_sub.add_parser("comb")
    cb.add_argument("--delay-ms", type=float, default=None)
    cb.add_argument("--path-diff-m", type=float, default=None)
    da = ac_sub.add_parser("digital")
    da.add_argument("--sample-rate", type=int, default=44100)
    da.add_argument("--bit-depth", type=int, default=24)
    da.add_argument("--buffer", type=int, default=256)
    bp = ac_sub.add_parser("bpm")
    bp.add_argument("bpm", type=float)
    mp = ac_sub.add_parser("mic")
    mp.add_argument("distance_cm", type=float)
    mp.add_argument("--pattern", default="cardioid")

    sub.add_parser("state", help="Live FL state (tempo, meter, playing, recording) from pitcherd")
    sub.add_parser("replay", help="Song position 0 + play")
    sub.add_parser("pitcherd", help="Run the single-owner MIDI daemon in the foreground")

    co = sub.add_parser("coach", help="Singing coach: timing offset vs rushing, pitch cents, best fix")
    co.add_argument("file_path")
    co.add_argument("--bpm", type=float, default=None)
    co.add_argument("--meter", default="4/4")
    co.add_argument("--grid", default="auto")
    co.add_argument("--key", default=None)

    me = sub.add_parser("melody", help="Extract sung melody notes + key for accompaniment")
    me.add_argument("file_path")
    me.add_argument("--bpm", type=float, default=None)
    me.add_argument("--meter", default="4/4")
    me.add_argument("--quantize", default="1/16")

    te = sub.add_parser("tempo", help="Estimate top-2 BPM/meter candidates from a WAV")
    te.add_argument("file_path")

    dr = sub.add_parser("drums", help="Write a step pattern to a Channel Rack channel (setGridBit)")
    dr.add_argument("channel", type=int)
    dr.add_argument("pattern")

    em = sub.add_parser("export-mid", help="Export chords/melody/drums to a .mid in the safe export folder")
    em.add_argument("filename")
    em.add_argument("--bpm", type=float, default=120.0)
    em.add_argument("--meter", default="4/4")
    em.add_argument("--chords", default=None)
    em.add_argument("--melody", default=None)
    em.add_argument("--drums", default=None, help='JSON like {"kick":"x...x...","snare":"....x..."}')

    vo = sub.add_parser("voice", help="Run the local 'Hey Studio' wake-word loop (faster-whisper)")
    vo.add_argument("--device-id", type=int, default=0)
    vo.add_argument("--model", default="tiny.en")

    wa = sub.add_parser("watch", help="Watch FL's Audio\\Recorded folder read-only and analyse new takes")
    wa.add_argument("--folder", default=None)

    es = sub.add_parser("escalate", help="Build the <=300-token escalation packet for an utterance")
    es.add_argument("text")

    kn = sub.add_parser("knowledge", help="Query FL Studio, DJ, instruments, plugins, mixing & mastering skills")
    kn_sub = kn.add_subparsers(dest="kn_cmd", required=True)
    kn_sub.add_parser("topics")
    kt = kn_sub.add_parser("topic")
    kt.add_argument("name")
    kt.add_argument("--full", action="store_true")
    ks = kn_sub.add_parser("search")
    ks.add_argument("query")
    ks.add_argument("--limit", type=int, default=5)

    return p


def run_cli(argv: list[str] | None = None) -> dict[str, Any]:
    args = _build_parser().parse_args(argv)
    bridge = DaemonProxy()

    if args.cmd == "brief":
        return studio_brief()
    if args.cmd == "safety-policy":
        return get_safety_policy()
    if args.cmd == "doctor":
        return run_doctor()
    if args.cmd == "connectors":
        return get_connector_configs()
    if args.cmd == "connect-ai":
        return install_ai_clients(apply=args.apply)
    if args.cmd == "install-script":
        return install_fl_script()
    if args.cmd == "talk":
        return RealtimeStudioAssistant(bridge).handle_utterance(args.utterance)
    if args.cmd == "mic-test":
        return test_microphone_signal(device_id=args.device_id, duration_sec=args.duration)
    if args.cmd == "transport":
        return bridge.transport_action(args.action, enabled=not args.disable, value=args.value, confirmed=args.confirm)
    if args.cmd == "mixer":
        return bridge.mixer_action(args.track, args.action, args.value, dest_track=args.dest_track)
    if args.cmd == "channel":
        return bridge.channel_action(args.channel, args.action, args.value)
    if args.cmd == "analyze":
        return analyze_wav(args.file_path, genre=args.genre, mode=args.mode)
    if args.cmd == "distribute":
        return check_distribution_readiness(args.file_path, platform=args.platform, genre=args.genre)
    if args.cmd == "acoustics":
        if args.ac_cmd == "wave":
            return wave_and_boundary_math(args.freq_hz, temp_c=args.temp_c)
        if args.ac_cmd == "room-modes":
            return room_modes(args.length_m, args.width_m, args.height_m, temp_c=args.temp_c)
        if args.ac_cmd == "comb":
            return comb_filter_and_phase(delay_ms=args.delay_ms, path_diff_m=args.path_diff_m)
        if args.ac_cmd == "digital":
            return digital_audio_math(sample_rate=args.sample_rate, bit_depth=args.bit_depth, buffer_samples=args.buffer)
        if args.ac_cmd == "bpm":
            return bpm_timing_grid(args.bpm)
        if args.ac_cmd == "mic":
            return mic_placement_physics(args.distance_cm, polar_pattern=args.pattern)
    if args.cmd == "state":
        return bridge.get_state()
    if args.cmd == "replay":
        return RealtimeStudioAssistant(bridge).handle_utterance("replay")
    if args.cmd == "pitcherd":
        from .pitcherd import main as pitcherd_main

        pitcherd_main()
        return {"ok": True, "stopped": True}
    if args.cmd == "coach":
        from .coach import coach_take

        return coach_take(args.file_path, bpm=args.bpm, meter=args.meter, grid=args.grid, key=args.key)
    if args.cmd == "melody":
        from .coach import extract_vocal_melody_and_key

        return extract_vocal_melody_and_key(args.file_path, bpm=args.bpm, meter=args.meter, quantize=args.quantize)
    if args.cmd == "tempo":
        from .coach import estimate_bpm_and_meter

        return estimate_bpm_and_meter(args.file_path)
    if args.cmd == "drums":
        from .midi_builder import parse_step_pattern

        try:
            _, bits, vels = parse_step_pattern(args.pattern)
        except ValueError as exc:
            return {"ok": False, "code": "INVALID_VALUE", "message": str(exc)}
        return bridge.set_grid(args.channel, bits, vels, 0)
    if args.cmd == "export-mid":
        from .midi_builder import drum_pattern_events, melody, progression, write_midi

        tracks = []
        try:
            if args.chords:
                tracks.append({"name": "Chords", "events": progression(args.chords, channel=1)})
            if args.melody:
                tracks.append({"name": "Melody", "events": melody(args.melody, channel=2)})
            if args.drums:
                tracks.append({"name": "Drums", "events": drum_pattern_events(json.loads(args.drums), channel=10)})
        except (ValueError, TypeError) as exc:
            return {"ok": False, "code": "INVALID_VALUE", "message": str(exc)}
        if not tracks:
            return {"ok": False, "code": "EMPTY_INPUT", "message": "Give --chords, --melody and/or --drums."}
        return write_midi(args.filename, tracks, args.bpm, args.meter)
    if args.cmd == "voice":
        return _run_voice(bridge, args.device_id, args.model)
    if args.cmd == "watch":
        return _run_watch(args.folder)
    if args.cmd == "escalate":
        from .escalation import build_escalation_packet

        return build_escalation_packet(args.text, state=RealtimeStudioAssistant(bridge)._live_state())
    if args.cmd == "knowledge":
        if args.kn_cmd == "topics":
            return {"ok": True, "topics": list_topics()}
        if args.kn_cmd == "topic":
            return get_topic(args.name, compact=not args.full)
        if args.kn_cmd == "search":
            return search_knowledge(args.query, limit=args.limit, compact=True)

    return {"ok": False, "code": "UNKNOWN_COMMAND", "message": "Command not handled."}


def _run_voice(bridge: Any, device_id: int, model: str) -> dict[str, Any]:
    import threading

    from .voice import TTS, FasterWhisperTranscriber, VoiceLoop, mic_frames
    from .win_audio_midi import WaveInStream

    def recording() -> bool:
        return bool(bridge.get_state().get("state", {}).get("recording"))

    router = RealtimeStudioAssistant(bridge)
    loop = VoiceLoop(FasterWhisperTranscriber(model), router.handle_utterance, recording, tts=TTS(recording))
    stream = WaveInStream(device_id=device_id, sample_rate=16000)
    opened = stream.open()
    if not opened.get("ok"):
        return opened
    stop = threading.Event()
    print(json.dumps({"ok": True, "listening": "Say 'Hey Studio, <command>'. Ctrl+C to stop."}), flush=True)
    try:
        for frame in mic_frames(stream, stop=stop):
            for ev in loop.process(frame):
                print(json.dumps(ev), flush=True)
    except KeyboardInterrupt:
        stop.set()
    finally:
        stream.close()
    return {"ok": True, "events": len(loop.events)}


def _run_watch(folder: str | None) -> dict[str, Any]:
    import time
    from pathlib import Path

    from .take_watcher import TakeWatcher, default_recorded_dir

    f = Path(folder) if folder else default_recorded_dir()
    if f is None or not f.is_dir():
        return {"ok": False, "code": "FOLDER_NOT_FOUND", "message": "Pass --folder with FL's Audio\\Recorded path."}
    w = TakeWatcher(f, on_take=lambda r: print(json.dumps(r), flush=True))
    started = w.start()
    if not started.get("ok"):
        return started
    print(json.dumps(started), flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        w.stop()
    return {"ok": True, "takes": len(w.results)}


def main() -> None:
    print(json.dumps(run_cli(), indent=2, default=str))


if __name__ == "__main__":
    main()
