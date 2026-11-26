"""Comprehensive verification suite for FL Studio AI Assistant."""

from __future__ import annotations

import json
import types
import wave
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fl_assistant.acoustics import (
    bpm_timing_grid,
    comb_filter_and_phase,
    digital_audio_math,
    mic_placement_physics,
    room_modes,
    speed_of_sound_ms,
    wave_and_boundary_math,
)
from fl_assistant.analyzer import analyze_wav, check_distribution_readiness
from fl_assistant.bridge import CC_MAP, FLBridge
from fl_assistant.cli import run_cli
from fl_assistant.connectors import install_ai_clients
from fl_assistant.doctor import find_virtual_midi_ports, run_doctor, studio_brief
from fl_assistant.fl_script import device_FLAssistant as fl_script
from fl_assistant.installer import install_fl_script
from fl_assistant.knowledge import get_topic, list_topics, search_knowledge
from fl_assistant.mcp_server import mcp
from fl_assistant.realtime import RealtimeStudioAssistant
from fl_assistant.safety import check_fl_write_allowed, get_safety_policy
from fl_assistant.server import app
from fl_assistant.win_audio_midi import encode_midi_cc


def _write_wav(path: Path, samples: np.ndarray, sample_rate: int = 44100) -> None:
    """Write float32 [-1, 1] numpy array (N,) or (N, 2) to 16-bit PCM WAV."""
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    channels = 1 if pcm.ndim == 1 else pcm.shape[1]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def test_encode_midi_cc_and_bounds():
    dword = encode_midi_cc(16, 20, 127)
    assert dword == (0xBF | (20 << 8) | (127 << 16))
    with pytest.raises(ValueError):
        encode_midi_cc(17, 20, 127)
    with pytest.raises(ValueError):
        encode_midi_cc(16, 128, 127)
    with pytest.raises(ValueError):
        encode_midi_cc(16, 20, 128)


def test_virtual_midi_port_selection():
    ports = {
        "inputs": [{"id": 0, "name": "FLAssistant", "direction": "in"}],
        "outputs": [
            {"id": 0, "name": "Microsoft GS Wavetable Synth", "direction": "out"},
            {"id": 1, "name": "FLAssistant", "direction": "out"},
        ],
    }
    res = find_virtual_midi_ports(ports)
    assert res["has_virtual_bridge"] is True
    assert res["out_port"]["id"] == 1
    assert res["in_port"]["id"] == 0


def test_bridge_full_surface_and_missing_port_error():
    sent: list[tuple[int, int]] = []

    def fake_send(port_id: int, dword: int) -> dict:
        sent.append((port_id, dword))
        return {"ok": True, "port_id": port_id, "message_dword": dword}

    def fake_ports() -> dict:
        return {"inputs": [], "outputs": [{"id": 2, "name": "loopMIDI Port", "direction": "out"}]}

    bridge = FLBridge(sender=fake_send, port_lister=fake_ports)
    assert bridge.transport_action("play")["ok"] is True
    assert bridge.transport_action("pattern_jump", value=4)["ok"] is True
    assert sent[-1] == (2, encode_midi_cc(16, CC_MAP["pattern_jump"], 4))

    assert bridge.mixer_action(3, "volume", 0.5)["ok"] is True
    assert bridge.mixer_action(3, "route_to", True, dest_track=10)["ok"] is True
    assert sent[-1] == (2, encode_midi_cc(16, CC_MAP["mixer_route_toggle"], 127))

    assert bridge.channel_action(1, "mute", True)["ok"] is True
    assert bridge.set_plugin_param(2, 1, 5, 0.25, target="mixer")["ok"] is True
    assert bridge.set_plugin_param(0, 0, 3, 0.75, target="channel")["ok"] is True

    no_port_bridge = FLBridge(sender=fake_send, port_lister=lambda: {"inputs": [], "outputs": []})
    err = no_port_bridge.transport_action("stop")
    assert err["ok"] is False
    assert err["code"] == "NO_VIRTUAL_MIDI"


def test_fl_controller_script_handles_full_cc_and_sysex(monkeypatch):
    calls: list[tuple] = []

    fake_transport = types.SimpleNamespace(
        isPlaying=lambda: False,
        start=lambda: calls.append(("start",)),
        stop=lambda: calls.append(("stop",)),
        isRecording=lambda: False,
        record=lambda: calls.append(("record",)),
        setLoopMode=lambda: calls.append(("loop_mode",)),
        setSongPos=lambda pos: calls.append(("song_pos", pos)),
        globalTransport=lambda cmd, val: calls.append(("global", cmd, val)),
    )
    fake_mixer = types.SimpleNamespace(
        trackCount=lambda: 126,
        setTrackNumber=lambda t: calls.append(("select_track", t)),
        isTrackArmed=lambda t: False,
        armTrack=lambda t: calls.append(("arm", t)),
        isTrackMuted=lambda t: False,
        muteTrack=lambda t: calls.append(("mute", t)),
        isTrackSolo=lambda t: False,
        soloTrack=lambda t: calls.append(("solo", t)),
        setTrackVolume=lambda t, v: calls.append(("vol", t, v)),
        setTrackPan=lambda t, p: calls.append(("pan", t, p)),
        setRouteTo=lambda src, dst, val, upd: calls.append(("route", src, dst, val)),
        getTrackPeaks=lambda t, mode: 0.5,
    )
    fake_channels = types.SimpleNamespace(
        channelCount=lambda: 16,
        selectOneChannel=lambda c: calls.append(("select_ch", c)),
        muteChannel=lambda c, v: calls.append(("mute_ch", c, v)),
        soloChannel=lambda c, v: calls.append(("solo_ch", c, v)),
        setChannelVolume=lambda c, v: calls.append(("vol_ch", c, v)),
        setChannelPan=lambda c, p: calls.append(("pan_ch", c, p)),
    )
    fake_patterns = types.SimpleNamespace(
        patternNumber=lambda: 3,
        jumpToPattern=lambda p: calls.append(("pattern_jump", p)),
    )
    fake_plugins = types.SimpleNamespace(
        isValid=lambda idx, s: True,
        setParamValue=lambda v, p, idx, s: calls.append(("param", idx, s, p, v)),
    )
    fake_device = types.SimpleNamespace(
        midiOutSysex=lambda data: calls.append(("sysex", bytes(data)))
    )
    fake_ui = types.SimpleNamespace(setHintMsg=lambda msg: calls.append(("hint", msg)))

    monkeypatch.setattr(fl_script, "transport", fake_transport)
    monkeypatch.setattr(fl_script, "mixer", fake_mixer)
    monkeypatch.setattr(fl_script, "channels", fake_channels)
    monkeypatch.setattr(fl_script, "patterns", fake_patterns)
    monkeypatch.setattr(fl_script, "plugins", fake_plugins)
    monkeypatch.setattr(fl_script, "device", fake_device)
    monkeypatch.setattr(fl_script, "ui", fake_ui)

    def send_evt(cc: int, val: int) -> bool:
        evt = types.SimpleNamespace(status=0xBF, data1=cc, data2=val, handled=False)
        fl_script.OnMidiMsg(evt)
        return evt.handled

    assert send_evt(CC_MAP["ping"], 127) is True
    assert send_evt(CC_MAP["play"], 127) is True
    assert send_evt(CC_MAP["pattern_jump"], 5) is True
    assert send_evt(CC_MAP["mixer_select_track"], 4) is True
    assert send_evt(CC_MAP["mixer_route_dest"], 12) is True
    assert send_evt(CC_MAP["mixer_route_toggle"], 127) is True
    assert send_evt(CC_MAP["channel_select"], 2) is True
    assert send_evt(CC_MAP["channel_mute"], 127) is True
    assert send_evt(CC_MAP["plugin_slot"], 127) is True
    assert send_evt(CC_MAP["plugin_param_idx"], 9) is True
    assert send_evt(CC_MAP["plugin_param_val"], 64) is True

    assert any(c[0] == "sysex" and c[1].startswith(b"\xf0\x7dFL") for c in calls)
    assert ("pattern_jump", 5) in calls
    assert ("route", 4, 12, 1) in calls
    assert ("mute_ch", 2, 1) in calls
    assert any(c[:4] == ("param", 2, -1, 9) for c in calls)


def test_installer_deploys_to_custom_hardware_dir(tmp_path):
    res = install_fl_script(custom_hardware_dir=str(tmp_path))
    assert res["ok"] is True
    deployed = tmp_path / "FLAssistant" / "device_FLAssistant.py"
    assert deployed.exists()
    assert "# name=FL Studio AI Assistant" in deployed.read_text(encoding="utf-8")


def test_safety_restriction_blocks_fl_files_and_dirs(tmp_path):
    # FL Studio installation folders & binaries must still be blocked
    prog_dir = tmp_path / "Program Files" / "Image-Line" / "FL Studio"
    blocked = install_fl_script(custom_hardware_dir=str(prog_dir))
    assert blocked["ok"] is False
    assert blocked["code"] == "FL_FILES_RESTRICTED"
    assert not (prog_dir / "FLAssistant" / "device_FLAssistant.py").exists()

    for bad_path in (
        r"C:\Program Files\Image-Line\FL Studio 2024\FL64.exe",
        tmp_path / "Program Files" / "Image-Line" / "readme.txt",
        tmp_path / "synth.vst3",
        tmp_path / "plugin.dll",
    ):
        guard = check_fl_write_allowed(bad_path)
        assert guard["ok"] is False
        assert guard["code"] == "FL_FILES_RESTRICTED"

    # User content (.flp, .fst, Settings\Hardware) and non-FL paths are writable
    assert check_fl_write_allowed(tmp_path / "my_beat.flp")["ok"] is True
    assert check_fl_write_allowed(tmp_path / "vocal_chain.fst")["ok"] is True
    assert check_fl_write_allowed(tmp_path / "export_analysis.json")["ok"] is True
    policy = get_safety_policy()
    assert policy["read_only_on_fl_install"] is True
    assert policy["read_only_on_fl_files"] is False


def test_acoustics_physics_calculations():
    assert 343.0 <= speed_of_sound_ms(20.0) <= 343.5
    assert 331.0 <= speed_of_sound_ms(0.0) <= 331.5

    w = wave_and_boundary_math(100.0, temp_c=20.0)
    assert w["ok"] is True
    assert abs(w["quarter_wave_sbir_null_m"] - 0.858) < 0.01

    rm = room_modes(4.0, 3.0, 2.5, temp_c=20.0)
    assert rm["ok"] is True
    assert any(abs(m["freq_hz"] - 42.9) < 0.3 for m in rm["axial_modes"])

    cb = comb_filter_and_phase(delay_ms=1.0)
    assert cb["ok"] is True
    assert cb["first_5_cancellation_notches_hz"][0] == 500.0
    assert cb["first_5_cancellation_notches_hz"][1] == 1500.0

    da = digital_audio_math(sample_rate=48000, bit_depth=24, buffer_samples=128)
    assert da["nyquist_limit_hz"] == 24000.0
    assert da["theoretical_snr_db"] == 146.24
    assert abs(da["one_way_buffer_ms"] - 2.67) < 0.05

    grid = bpm_timing_grid(120.0)
    assert grid["grid_ms"]["1_4_note_ms"] == 500.0
    assert grid["grid_ms"]["1_8_note_ms"] == 250.0

    mic = mic_placement_physics(40.0, "cardioid")
    assert abs(mic["spl_diff_vs_20cm_db"] - (-6.02)) < 0.05


def test_knowledge_engine_full_domains_and_compact_mode():
    topics = list_topics()
    keys = {t["topic"] for t in topics}
    assert {
        "physics_of_sound_and_air",
        "fl_studio_architecture",
        "instruments_and_sound_design",
        "dj_and_live_performance",
        "complete_plugin_skills",
        "music_theory_and_composition",
        "recording_engineering",
        "production_and_arrangement",
        "mixing_engineering",
        "mastering_engineering",
        "media_translation_and_distribution",
        "user_problems_fix_matrix",
    } <= keys
    compact_dj = get_topic("dj_and_live_performance", compact=True)
    assert compact_dj["ok"] is True and len(compact_dj["points"]) > 0
    assert get_topic("nonexistent")["ok"] is False

    for kw in ("Camelot", "WaveShaper", "Fruity Limiter", "Spotify"):
        res = search_knowledge(kw, limit=3, compact=True)
        assert res["ok"] is True and res["count"] > 0


def test_analyzer_lufs_true_peak_and_distribution_readiness(tmp_path):
    sr = 48000
    t = np.linspace(0, 1.2, int(sr * 1.2), endpoint=False)

    # 1. Clean 1 kHz sine at -14 dB (~0.2 amp) -> check LUFS + all distribution platforms
    sine = 0.2 * np.sin(2 * np.pi * 1000.0 * t)
    sine_path = tmp_path / "sine_1k.wav"
    _write_wav(sine_path, sine, sr)
    res_sine = analyze_wav(sine_path, genre="pop", mode="mix")
    assert res_sine["ok"] is True
    assert -18.5 <= res_sine["metrics"]["integrated_lufs"] <= -16.5
    assert res_sine["metrics"]["true_peak_dbtp"] < -13.0

    dist = check_distribution_readiness(sine_path, platform="all", genre="pop")
    assert dist["ok"] is True
    assert {"spotify", "apple_music", "youtube", "tiktok_reels", "club_dj_wav", "broadcast_ebu_r128"} <= set(dist["platforms"].keys())
    assert dist["platforms"]["spotify"]["true_peak_pass"] is True

    # 2. Sub-heavy 45 Hz sine (no upper harmonics) -> triggers phone translation hint
    sub_only = 0.4 * np.sin(2 * np.pi * 45.0 * t)
    sub_path = tmp_path / "sub_only.wav"
    _write_wav(sub_path, sub_only, sr)
    dist_sub = check_distribution_readiness(sub_path, platform="tiktok_reels", genre="trap")
    assert dist_sub["ok"] is True
    assert any("WaveShaper" in msg or "phones" in msg for msg in dist_sub["translation_checks"])

    # 3. Clipping + Muddy 300 Hz wave
    muddy_clip = 1.5 * np.sin(2 * np.pi * 300.0 * t)
    mud_path = tmp_path / "mud_clip.wav"
    _write_wav(mud_path, muddy_clip, sr)
    res_mud = analyze_wav(mud_path, genre="trap", mode="mix")
    assert res_mud["ok"] is True
    assert res_mud["metrics"]["clipped_samples"] > 100
    assert res_mud["metrics"]["band_balance_pct"]["low_mid"] > 90.0

    # 4. Stereo inverted-phase 60 Hz sub-bass
    sub_l = 0.3 * np.sin(2 * np.pi * 60.0 * t)
    stereo = np.stack([sub_l, -sub_l], axis=1)
    phase_path = tmp_path / "phase_sub.wav"
    _write_wav(phase_path, stereo, sr)
    res_phase = analyze_wav(phase_path, genre="general", mode="master")
    assert res_phase["ok"] is True
    assert res_phase["metrics"]["stereo_correlation"] < -0.9
    assert res_phase["metrics"]["sub_120hz_correlation"] < -0.9

    # 5. Short (<0.4s) WAV fallback + missing file
    short_path = tmp_path / "short.wav"
    _write_wav(short_path, 0.2 * np.sin(2 * np.pi * 440.0 * t[:2000]), sr)
    assert analyze_wav(short_path)["ok"] is True
    assert analyze_wav(tmp_path / "does_not_exist.wav")["code"] == "FILE_NOT_FOUND"


def test_realtime_zero_token_router():
    sent: list[tuple[int, int]] = []
    bridge = FLBridge(
        sender=lambda p, d: sent.append((p, d)) or {"ok": True, "port_id": p, "message_dword": d},
        port_lister=lambda: {"inputs": [], "outputs": [{"id": 1, "name": "FLAssistant", "direction": "out"}]},
    )
    rt = RealtimeStudioAssistant(bridge)

    r_rec = rt.handle_utterance("arm track 2 and start recording")
    assert r_rec["ok"] is True and r_rec["tokens_used"] == 0 and r_rec["handled_locally"] is True
    assert r_rec["awaiting_confirmation"] is True and sent == []  # record needs an explicit confirm
    r_ok = rt.handle_utterance("confirm")
    assert r_ok["ok"] is True
    assert any(d == encode_midi_cc(16, CC_MAP["mixer_arm"], 127) for _, d in sent)
    assert any(d == encode_midi_cc(16, CC_MAP["record"], 127) for _, d in sent)

    r_vol = rt.handle_utterance("set track 3 volume to 65%")
    assert r_vol["ok"] is True and r_vol["tokens_used"] == 0

    r_bpm = rt.handle_utterance("bpm 140")
    assert r_bpm["ok"] is True and "Fruity Reeverb 2" in r_bpm["suggestion"]

    r_kb = rt.handle_utterance("808 disappears on phone speakers")
    assert r_kb["ok"] is True and r_kb["tokens_used"] == 0 and "WaveShaper" in r_kb["reply"]

    r_creative = rt.handle_utterance("zyxwvut write me a surreal poem about mars")
    assert r_creative["escalate_to_ai"] is True


def test_install_ai_clients_merges_safely(tmp_path):
    ag_path = tmp_path / "mcp_config.json"
    ag_path.write_text("", encoding="utf-8")  # Empty 0-byte file like Antigravity default

    claude_path = tmp_path / "claude_desktop_config.json"
    claude_path.write_text(
        json.dumps({"preferences": {"theme": "dark"}, "mcpServers": {"other-tool": {"command": "echo"}}}),
        encoding="utf-8",
    )

    res = install_ai_clients(
        apply=True,
        paths_override={"antigravity": ag_path, "claude_desktop": claude_path},
    )
    assert res["ok"] is True
    ag_data = json.loads(ag_path.read_text(encoding="utf-8"))
    assert "fl-studio-assistant" in ag_data["mcpServers"]

    cl_data = json.loads(claude_path.read_text(encoding="utf-8"))
    assert cl_data["preferences"]["theme"] == "dark"
    assert "other-tool" in cl_data["mcpServers"]
    assert "fl-studio-assistant" in cl_data["mcpServers"]
    assert (tmp_path / "claude_desktop_config.json.bak").exists()


def test_fastapi_realtime_distribute_openapi_cli_and_mcp(tmp_path):
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/openapi.json").status_code == 200
    assert client.get("/api/safety-policy").json()["read_only_on_fl_install"] is True
    assert "ready" in client.get("/api/brief").json()
    assert client.get("/api/connectors").json()["mcp_stdio"]["mcpServers"]["fl-studio-assistant"]
    assert client.get("/api/acoustics/bpm?bpm=128").json()["grid_ms"]["1_4_note_ms"] == 468.75
    assert client.post("/api/acoustics/room-modes", json={"length_m": 4.2, "width_m": 3.5, "height_m": 2.6}).status_code == 200
    assert client.get("/api/knowledge/search?q=muddy").json()["count"] > 0
    assert client.post("/api/realtime/command", json={"text": "bpm 140"}).json()["tokens_used"] == 0

    from fl_assistant.server import SESSION_TOKEN

    with client.websocket_connect(f"/ws/realtime?token={SESSION_TOKEN}") as ws:
        welcome = ws.receive_json()
        assert welcome["type"] == "welcome"
        ws.send_json({"text": "bpm 128"})
        reply = ws.receive_json()
        assert reply["type"] == "reply" and reply["ok"] is True

    assert client.post("/api/fl/transport", json={"action": "explode"}).status_code == 422

    sr = 44100
    t = np.linspace(0, 0.6, int(sr * 0.6), endpoint=False)
    wav_path = tmp_path / "clean.wav"
    _write_wav(wav_path, 0.2 * np.sin(2 * np.pi * 440.0 * t), sr)
    with wav_path.open("rb") as f:
        r_ana = client.post("/api/analyze", files={"file": ("clean.wav", f, "audio/wav")}, data={"genre": "pop", "mode": "mix"})
    assert r_ana.status_code == 200 and r_ana.json()["ok"] is True

    with wav_path.open("rb") as f:
        r_dist = client.post("/api/distribute", files={"file": ("clean.wav", f, "audio/wav")}, data={"platform": "spotify", "genre": "pop"})
    assert r_dist.status_code == 200 and "spotify" in r_dist.json()["platforms"]

    assert run_cli(["brief"])["ok"] is True
    assert run_cli(["safety-policy"])["read_only_on_fl_install"] is True
    assert run_cli(["talk", "bpm 120"])["tokens_used"] == 0
    assert run_cli(["distribute", str(wav_path), "--platform", "spotify"])["ok"] is True

    tool_names = {t.name for t in mcp._tool_manager.list_tools()}
    assert {
        "get_studio_brief",
        "get_fl_safety_policy",
        "check_fl_setup",
        "test_microphone",
        "fl_transport",
        "fl_mixer",
        "fl_channel",
        "fl_plugin_param",
        "realtime_command",
        "analyze_audio_file",
        "check_distribution",
        "calc_wave_and_sbir",
        "calc_room_modes",
        "calc_comb_filter",
        "calc_digital_audio_latency",
        "calc_bpm_timing",
        "calc_mic_physics",
        "list_audio_skills",
        "get_audio_skill",
        "search_audio_skills",
        "get_ai_connection_configs",
        "connect_claude_and_antigravity",
    } <= tool_names

    assert len(mcp._resource_manager._templates) >= 1
    assert len(mcp._prompt_manager._prompts) >= 2
    assert studio_brief()["ok"] is True
    assert run_doctor()["ok"] is True
