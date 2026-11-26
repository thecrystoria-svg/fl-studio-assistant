"""Phase 0 — bridge value validation, confirmation gate (record/undo/save), and CC v1 parity with the FL script."""

from __future__ import annotations

import ast
import math
import types
from pathlib import Path

import pytest

import fl_assistant
from fl_assistant.bridge import CC_MAP, CONTROL_CHANNEL, FLBridge, needs_confirmation
from fl_assistant.fl_script import device_FLAssistant as fl_script
from fl_assistant.win_audio_midi import encode_midi_cc

SCRIPT = Path(fl_assistant.__file__).resolve().parent / "fl_script" / "device_FLAssistant.py"


def _decode(dword: int) -> tuple[int, int, int]:
    return (dword & 0x0F) + 1, (dword >> 8) & 0x7F, (dword >> 16) & 0x7F


@pytest.fixture()
def rig():
    sent: list[tuple[int, int, int]] = []

    def sender(port: int, dword: int) -> dict:
        sent.append(_decode(dword))
        return {"ok": True}

    bridge = FLBridge(sender=sender, port_lister=lambda: {"inputs": [], "outputs": [{"id": 4, "name": "FLAssistant", "direction": "out"}]})
    return bridge, sent


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf"), "abc", None, [1]])
@pytest.mark.parametrize("action", ["volume", "pan"])
def test_mixer_non_finite_or_junk_values_rejected_before_any_midi(rig, bad, action):
    bridge, sent = rig
    res = bridge.mixer_action(3, action, bad)
    assert res["ok"] is False and res["code"] == "INVALID_VALUE"
    assert sent == []  # not even the track-select CC


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), "maybe", None])
def test_mixer_and_channel_bool_actions_reject_junk(rig, bad):
    bridge, sent = rig
    assert bridge.mixer_action(1, "mute", bad)["code"] == "INVALID_VALUE"
    assert bridge.channel_action(1, "solo", bad)["code"] == "INVALID_VALUE"
    assert sent == []


@pytest.mark.parametrize("val,expected", [("false", 0), ("off", 0), ("0", 0), (0, 0), ("true", 127), ("on", 127), (1, 127), (True, 127)])
def test_bool_strings_are_parsed_not_truthy(rig, val, expected):
    bridge, sent = rig
    assert bridge.mixer_action(2, "mute", val)["ok"] is True
    assert sent[-1] == (16, CC_MAP["mixer_mute"], expected)


def test_channel_and_plugin_reject_non_finite(rig):
    bridge, sent = rig
    assert bridge.channel_action(1, "volume", float("nan"))["code"] == "INVALID_VALUE"
    assert bridge.set_plugin_param(1, 0, 3, float("inf"))["code"] == "INVALID_VALUE"
    assert bridge.set_plugin_param(1, 0, 3, float("nan"))["code"] == "INVALID_VALUE"
    assert bridge.transport_action("song_pos", value=float("nan"))["code"] == "INVALID_VALUE"
    assert bridge.transport_action("pattern_jump", value="abc")["code"] == "INVALID_PATTERN"
    assert bridge.transport_action("pattern_jump", value=2.5)["code"] == "INVALID_PATTERN"
    assert sent == []


def test_valid_values_still_clamp_and_report_sent_value(rig):
    bridge, sent = rig
    assert bridge.mixer_action(3, "volume", 5.0)["value"] == 127
    assert bridge.mixer_action(3, "volume", -1)["value"] == 0
    r = bridge._send_cc(20, 200, "x")
    assert r["value"] == 127 and sent[-1] == (16, 20, 127)
    assert bridge.mixer_action(3, "pan", -1.0)["value"] == 1


def test_play_with_enabled_false_is_refused(rig):
    bridge, sent = rig
    res = bridge.transport_action("play", enabled=False)
    assert res["ok"] is False and res["code"] == "INVALID_ACTION"
    assert sent == []
    assert bridge.transport_action("play")["ok"] is True
    assert sent == [(16, CC_MAP["play"], 127)]


def test_save_is_cc29_and_needs_confirmation(rig):
    bridge, sent = rig
    assert CC_MAP["save"] == 29
    res = bridge.transport_action("save")
    assert res["ok"] is False and res["code"] == "CONFIRMATION_REQUIRED" and sent == []
    assert bridge.transport_action("save", confirmed=True)["ok"] is True
    assert sent == [(16, 29, 127)]


@pytest.mark.parametrize("action,enabled", [("record", True), ("undo", True), ("undo", False), ("save", True)])
def test_project_changing_actions_need_confirmation(rig, action, enabled):
    bridge, sent = rig
    assert needs_confirmation(action, enabled) is True
    res = bridge.transport_action(action, enabled=enabled)
    assert res["ok"] is False and res["code"] == "CONFIRMATION_REQUIRED"
    assert sent == []
    ok = bridge.transport_action(action, enabled=enabled, confirmed=True)
    assert ok["ok"] is True and sent[-1][1] == CC_MAP[action]


def test_record_off_and_safe_actions_need_no_confirmation(rig):
    bridge, sent = rig
    assert needs_confirmation("record", False) is False
    for action in ("stop", "ping", "metronome", "count_in"):
        assert bridge.transport_action(action)["ok"] is True
    assert bridge.transport_action("record", enabled=False)["ok"] is True
    assert sent[-1] == (16, CC_MAP["record"], 0)


def test_unknown_actions(rig):
    bridge, sent = rig
    assert bridge.transport_action("explode")["code"] == "INVALID_ACTION"
    assert bridge.mixer_action(1, "explode")["code"] == "INVALID_ACTION"
    assert bridge.channel_action(1, "explode")["code"] == "INVALID_ACTION"
    assert sent == []


# --------------------------------------------------------------------------------------------
# CC v1 parity with the FL controller script (static AST read; script is never executed in FL here)
# --------------------------------------------------------------------------------------------


def _script_constants() -> dict[str, int]:
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and isinstance(node.value, ast.Constant):
            out[node.targets[0].id] = node.value.value
    return out


def test_cc_constants_match_script():
    consts = _script_constants()
    script_cc = {k: v for k, v in consts.items() if k.startswith("CC_")}
    bridge_cc = {"CC_" + k.upper(): v for k, v in CC_MAP.items()}
    assert script_cc == bridge_cc
    assert consts["CONTROL_CHANNEL"] == CONTROL_CHANNEL - 1
    assert len(set(CC_MAP.values())) == len(CC_MAP)


@pytest.fixture()
def fake_fl(monkeypatch):
    calls: list[tuple] = []
    transport = types.SimpleNamespace(
        isPlaying=lambda: False, start=lambda: calls.append(("start",)), stop=lambda: calls.append(("stop",)),
        isRecording=lambda: False, record=lambda: calls.append(("record",)), setLoopMode=lambda: None,
        globalTransport=lambda cmd, val: calls.append(("global", cmd, val)), setSongPos=lambda p: None,
    )
    monkeypatch.setattr(fl_script, "transport", transport)
    monkeypatch.setattr(fl_script, "ui", types.SimpleNamespace(setHintMsg=lambda m: calls.append(("hint", m))))
    monkeypatch.setattr(fl_script, "midi", None)
    return calls


def _send(cc: int, val: int, status: int = 0xBF) -> bool:
    evt = types.SimpleNamespace(status=status, data1=cc, data2=val, handled=False)
    fl_script.OnMidiMsg(evt)
    return evt.handled


def test_script_play_value_zero_does_not_start_playback(fake_fl):
    assert _send(CC_MAP["play"], 0) is True
    assert ("start",) not in fake_fl
    assert _send(CC_MAP["play"], 127) is True
    assert ("start",) in fake_fl


def test_script_save_cc_triggers_fl_save_only_on_high_value(fake_fl):
    assert _send(CC_MAP["save"], 0) is True
    assert not any(c[0] == "global" for c in fake_fl)
    assert _send(CC_MAP["save"], 127) is True
    assert ("global", 105, 1) in fake_fl  # midi.FPT_Save inside FL (105 is only the no-midi-module fallback)


def test_script_ignores_other_channels_and_non_cc(fake_fl):
    assert _send(CC_MAP["play"], 127, status=0xB0) is False
    assert _send(CC_MAP["play"], 127, status=0x9F) is False
    assert fake_fl == []


def test_encode_roundtrip():
    for cc in (0, 20, 54, 127):
        for v in (0, 64, 127):
            assert _decode(encode_midi_cc(16, cc, v)) == (16, cc, v)
    assert math.isclose(0.65 * 127, 82.55)
