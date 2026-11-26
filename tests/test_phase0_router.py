"""Phase 0 — zero-token router: anchored grammar, negation/question safety, and record/undo confirmation."""

from __future__ import annotations

import pytest

from fl_assistant.bridge import CC_MAP, FLBridge
from fl_assistant.realtime import CONFIRM_TTL_SEC, RealtimeStudioAssistant

PLAY, STOP, REC, UNDO, SAVE = CC_MAP["play"], CC_MAP["stop"], CC_MAP["record"], CC_MAP["undo"], CC_MAP["save"]
SEL, ARM, MUTE, SOLO, VOL = (CC_MAP[k] for k in ("mixer_select_track", "mixer_arm", "mixer_mute", "mixer_solo", "mixer_volume"))
METRO, COUNT, PAT = CC_MAP["metronome"], CC_MAP["count_in"], CC_MAP["pattern_jump"]


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


@pytest.fixture()
def rt():
    sent: list[tuple[int, int]] = []

    def sender(port: int, dword: int) -> dict:
        sent.append(((dword >> 8) & 0x7F, (dword >> 16) & 0x7F))
        return {"ok": True}

    bridge = FLBridge(sender=sender, port_lister=lambda: {"inputs": [], "outputs": [{"id": 1, "name": "FLAssistant", "direction": "out"}]})
    clock = Clock()
    assistant = RealtimeStudioAssistant(
        bridge,
        brief_fn=lambda: {"ok": True, "ready": True, "next_fix": "Ready to record and mix."},
        clock=clock,
        mic_fn=lambda **kw: {"ok": True, "status": "healthy", "peak_dbfs": -9.0, "advice": "Clean."},
    )
    return assistant, sent, clock


# (utterance, expected CCs as (cc, value) list, expected intent or None)
GOLDEN: list[tuple[str, list[tuple[int, int]], str | None]] = [
    # --- direct commands -------------------------------------------------------------------
    ("play", [(PLAY, 127)], "play"),
    ("Play.", [(PLAY, 127)], "play"),
    ("please play", [(PLAY, 127)], "play"),
    ("hey studio, play the song", [(PLAY, 127)], "play"),
    ("can you play", [(PLAY, 127)], "play"),
    ("resume", [(PLAY, 127)], "play"),
    ("start playback now", [(PLAY, 127)], "play"),
    ("stop", [(STOP, 127)], "stop"),
    ("pause", [(STOP, 127)], "stop"),
    ("stop playback please", [(STOP, 127)], "stop"),
    ("stop recording", [(REC, 0)], "record_off"),
    ("record off", [(REC, 0)], "record_off"),
    ("mute track 3", [(SEL, 3), (MUTE, 127)], "mute"),
    ("unmute track 3", [(SEL, 3), (MUTE, 0)], "mute"),
    ("unmute track 3 please", [(SEL, 3), (MUTE, 0)], "mute"),
    ("solo track 2", [(SEL, 2), (SOLO, 127)], "solo"),
    ("unsolo track 2", [(SEL, 2), (SOLO, 0)], "solo"),
    ("track 5 mute", [(SEL, 5), (MUTE, 127)], "mute"),
    ("mixer 7 mute", [(SEL, 7), (MUTE, 127)], "mute"),
    ("insert 3 solo", [(SEL, 3), (SOLO, 127)], "solo"),
    ("arm track 1", [(SEL, 1), (ARM, 127)], "arm"),
    ("disarm track 2", [(SEL, 2), (ARM, 0)], "disarm"),
    ("set track 3 volume to 65%", [(SEL, 3), (VOL, 83)], "volume"),
    ("set the volume of track 4 to 50 percent", [(SEL, 4), (VOL, 64)], "volume"),
    ("track 2 level 100", [(SEL, 2), (VOL, 127)], "volume"),
    ("metronome", [(METRO, 127)], "metronome"),
    ("toggle the metronome", [(METRO, 127)], "metronome"),
    ("count in", [(COUNT, 127)], "count_in"),
    ("count-in", [(COUNT, 127)], "count_in"),
    ("go to pattern 4", [(PAT, 4)], "pattern"),
    ("pattern 12", [(PAT, 12)], "pattern"),
    # --- staged (need 'confirm'): nothing is sent yet -----------------------------------------
    ("record", [], "record"),
    ("start recording", [], "record"),
    ("record track 2", [], "record"),
    ("arm track 2 and start recording", [], "record"),
    ("undo", [], "undo"),
    ("undo that", [], "undo"),
    ("save", [], "save"),
    ("save the project", [], "save"),
    ("please save my project", [], "save"),
    # --- traps: must never send MIDI ----------------------------------------------------------
    ("how do I record vocals", [], None),
    ("don't record yet", [], "negated"),
    ("do not stop the playback", [], "negated"),
    ("never mute track 3", [], "negated"),
    ("what does undo do", [], None),
    ("should I save my preset", [], None),
    ("don't save", [], "negated"),
    ("do not save the project yet", [], "negated"),
    ("how do I save a template", [], None),
    ("save me from this mix", [], None),
    ("make track 4 warmer", [], None),
    ("mute track 3 at the start", [], None),
    ("play pattern 3", [], None),
    ("where do I start mixing", [], None),
    ("why is the metronome so quiet", [], None),
    ("status of track 2 volume", [], None),
    ("record at 120 bpm", [], "bpm"),
    ("bpm 140", [], "bpm"),
    ("what reverb pre-delay at 128 bpm?", [], "bpm"),
    ("is fl ready", [], "status"),
    ("check setup", [], "status"),
    ("check mic", [], "mic_check"),
    ("mixer 130 mute", [], "mute"),
    ("set track 3 volume to 150%", [], "volume"),
    ("the record label called", [], None),
    ("player stats", [], None),
    ("stopwatch", [], None),
    ("warm up the mix", [], None),
    ("can i play guitar on track 2?", [], None),
    ("how to solo a track", [], None),
    ("pausing the beat feels weird", [], None),
    ("yes", [], "confirm"),
    ("cancel", [], "confirm"),
]


def test_golden_table_has_at_least_60_phrases():
    assert len(GOLDEN) >= 60


@pytest.mark.parametrize("utterance,expected,intent", GOLDEN, ids=[g[0] for g in GOLDEN])
def test_golden_phrases(rt, utterance, expected, intent):
    assistant, sent, _ = rt
    res = assistant.handle_utterance(utterance)
    assert sent == expected, f"{utterance!r} sent {sent}, reply={res.get('reply')!r}"
    assert res["tokens_used"] == 0
    if intent is not None:
        assert res["intent"] == intent, res


def test_staged_commands_report_confirmation(rt):
    assistant, sent, _ = rt
    res = assistant.handle_utterance("record track 2")
    assert res["awaiting_confirmation"] is True and res["code"] == "CONFIRMATION_REQUIRED"
    assert "confirm" in res["reply"].lower()
    assert sent == []


def test_confirm_executes_record_with_arm_then_play(rt):
    assistant, sent, _ = rt
    assistant.handle_utterance("arm track 2 and start recording")
    res = assistant.handle_utterance("confirm")
    assert res["ok"] is True and res["intent"] == "record"
    assert sent == [(SEL, 2), (ARM, 127), (REC, 127), (PLAY, 127)]


def test_save_executes_only_after_confirm(rt):
    assistant, sent, _ = rt
    res = assistant.handle_utterance("save the project")
    assert res["awaiting_confirmation"] is True and sent == []
    done = assistant.handle_utterance("confirm save")
    assert done["ok"] is True and done["intent"] == "save" and sent == [(SAVE, 127)]


def test_save_then_unrelated_or_question_never_saves(rt):
    assistant, sent, _ = rt
    assistant.handle_utterance("save")
    assistant.handle_utterance("should I save?")
    assistant.handle_utterance("yes")
    assert sent == []


@pytest.mark.parametrize("yes", ["yes", "Yes, do it", "go ahead", "confirm undo", "confirmed"])
def test_confirm_phrases_execute_undo(rt, yes):
    assistant, sent, _ = rt
    assistant.handle_utterance("undo")
    assistant.handle_utterance(yes)
    assert sent == [(UNDO, 127)]


@pytest.mark.parametrize("no", ["cancel", "no", "never mind", "abort", "stop"])
def test_cancel_phrases_send_nothing(rt, no):
    assistant, sent, _ = rt
    assistant.handle_utterance("record")
    res = assistant.handle_utterance(no)
    assert sent == [] and res["intent"] == "cancel"
    assert assistant.handle_utterance("confirm")["intent"] == "confirm"  # nothing pending anymore
    assert sent == []


def test_confirmation_expires(rt):
    assistant, sent, clock = rt
    assistant.handle_utterance("undo")
    clock.t += CONFIRM_TTL_SEC + 1
    res = assistant.handle_utterance("confirm")
    assert sent == [] and "nothing" in res["reply"].lower()


def test_any_other_command_drops_the_pending_action(rt):
    assistant, sent, _ = rt
    assistant.handle_utterance("record")
    assistant.handle_utterance("play")
    assistant.handle_utterance("confirm")
    assert sent == [(PLAY, 127)]


def test_question_never_executes_even_with_pending(rt):
    assistant, sent, _ = rt
    assistant.handle_utterance("undo")
    assistant.handle_utterance("what does undo do?")
    assistant.handle_utterance("yes")
    assert sent == []


def test_brief_is_cached_between_replies(rt):
    calls = {"n": 0}

    def brief():
        calls["n"] += 1
        return {"ok": True, "ready": True, "next_fix": "x"}

    assistant, _, clock = rt
    assistant._brief_fn = brief
    for _ in range(5):
        assistant.handle_utterance("play")
    assert calls["n"] == 1
    clock.t += 11
    assistant.handle_utterance("play")
    assert calls["n"] == 2


def test_empty_input(rt):
    assistant, sent, _ = rt
    res = assistant.handle_utterance("   ")
    assert res["ok"] is False and res["code"] == "EMPTY_INPUT" and sent == []
