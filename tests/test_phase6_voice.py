"""Phase 6 — 'Hey Studio' wake loop, singing-safe recording gate, TTS mute, self-heal hysteresis, escalation."""

from __future__ import annotations

import ctypes
import json

import numpy as np
import pytest

from fl_assistant.bridge import FLBridge
from fl_assistant.escalation import TOKEN_BUDGET, build_escalation_packet, estimate_tokens
from fl_assistant.realtime import RealtimeStudioAssistant
from fl_assistant.selfheal import MixAutoTweaker
from fl_assistant.voice import TTS, EnergyVAD, VoiceLoop, gate, looks_sung, match_wake
import fl_assistant.win_audio_midi as wam

SR = 16000


# ------------------------------------------------------------------------------------- wake phrase & gate
@pytest.mark.parametrize("text,cmd", [("Hey Studio, play.", "play"), ("hey studio stop recording", "stop recording"),
                                      ("Hay studio mute track 3", "mute track 3"), ("Hey studios record track 2", "record track 2"),
                                      ("okay studio replay", "replay")])
def test_wake_variants(text, cmd):
    ok, rest = match_wake(text)
    assert ok and rest == cmd


@pytest.mark.parametrize("text", ["hey pitcher play", "studio play", "play the studio track", "hey there studio", ""])
def test_not_wake(text):
    assert match_wake(text)[0] is False


def test_gate_matrix():
    assert gate("hey studio play", 0.5, recording=False, singing=False).allow is True
    assert gate("hey studio", 0.99, False, False).allow is False
    # while recording: only stop/cut, high confidence, not sung
    assert gate("hey studio stop", 0.95, True, False).command == "stop"
    assert gate("hey studio cut", 0.95, True, False).command == "stop recording"
    assert gate("hey studio play", 0.99, True, False).allow is False
    assert gate("hey studio stop", 0.6, True, False).allow is False
    assert gate("hey studio stop", 0.95, True, True).allow is False
    assert gate("hey studio stop", float("nan"), True, False).allow is False
    assert gate("we sing hey studio lights tonight", 0.99, True, True).allow is False


# ------------------------------------------------------------------------------------- VAD & singing detector
def _speechish(dur, f0=140.0, seed=0):
    """Speech-like: short voiced syllables with gliding pitch and gaps."""
    rng = np.random.default_rng(seed)
    out = []
    t = 0.0
    while t < dur:
        syl = rng.uniform(0.08, 0.18)
        n = int(syl * SR)
        tt = np.arange(n) / SR
        f = f0 * (1 + 0.25 * np.sin(2 * np.pi * rng.uniform(2, 5) * tt)) * np.linspace(1.2, 0.8, n)
        out.append(0.3 * np.sin(2 * np.pi * np.cumsum(f) / SR) * np.hanning(n))
        gap = int(rng.uniform(0.03, 0.08) * SR)
        out.append(np.zeros(gap))
        t += syl + gap / SR
    return np.concatenate(out)


def _sung(dur, notes=(220.0, 247.0, 262.0)):
    seg = int(dur / len(notes) * SR)
    t = np.arange(seg) / SR
    return np.concatenate([0.3 * np.sin(2 * np.pi * f * t) * (1 + 0.02 * np.sin(2 * np.pi * 5.5 * t)) for f in notes])


def test_vad_emits_segments_with_noise_floor():
    rng = np.random.default_rng(1)
    noise = rng.normal(0, 0.003, SR)
    audio = np.concatenate([noise, _speechish(1.2), noise, noise, _speechish(0.8, seed=2), noise])
    vad = EnergyVAD(SR)
    segs = []
    for i in range(0, len(audio), 480):
        segs += vad.feed(audio[i : i + 480])
    assert len(segs) == 2
    assert 1.0 <= len(segs[0]) / SR <= 1.9 and 0.6 <= len(segs[1]) / SR <= 1.5
    assert vad.feed(np.array([np.nan] * 480, dtype=np.float32)) == []


def test_singing_vs_speech_heuristic():
    assert looks_sung(_sung(2.0), SR)["singing"] is True
    assert looks_sung(_speechish(1.5), SR)["singing"] is False
    assert looks_sung(np.zeros(1000), SR)["singing"] is False


class FakeTranscriber:
    def __init__(self, script):
        self.script = list(script)

    def __call__(self, audio, sr):
        return self.script.pop(0)


def _segment_audio():
    rng = np.random.default_rng(3)
    return np.concatenate([rng.normal(0, 0.002, SR // 2), _speechish(1.0), rng.normal(0, 0.002, SR)])


def test_voice_loop_blocks_singing_and_commands_while_recording():
    routed, spoken = [], []
    state = {"recording": True}
    tts = TTS(lambda: state["recording"], speaker=type("V", (), {"Speak": lambda self, t, f: spoken.append(t)})())
    loop = VoiceLoop(FakeTranscriber([("hey studio play", 0.99), ("hey studio stop", 0.95)]),
                     lambda c: routed.append(c) or {"reply": f"did {c}"}, lambda: state["recording"], tts=tts, sample_rate=SR)
    ev1 = loop.process(_segment_audio())
    assert ev1[0]["allowed"] is False and routed == []
    ev2 = loop.process(_segment_audio())
    assert ev2[0]["allowed"] is True and routed == ["stop"]
    assert spoken == [] and tts.muted_count == 1  # TTS muted while recording
    state["recording"] = False
    loop.transcriber = FakeTranscriber([("hey studio replay", 0.7)])
    loop.process(_segment_audio())
    assert routed[-1] == "replay" and spoken == ["did replay"]


def test_voice_loop_with_real_router_never_misfires_on_questions():
    sent = []
    br = FLBridge(sender=lambda p, d: sent.append(d) or {"ok": True}, port_lister=lambda: {"inputs": [], "outputs": [{"id": 1, "name": "FLA-Cmd"}]})
    rt = RealtimeStudioAssistant(br, brief_fn=lambda: {"ready": True, "next_fix": ""})
    loop = VoiceLoop(FakeTranscriber([("hey studio how do I record vocals", 0.9)]), rt.handle_utterance, lambda: False, sample_rate=SR)
    ev = loop.process(_segment_audio())
    assert ev[0]["allowed"] is True and sent == []


# ------------------------------------------------------------------------------------- continuous mic (fake winmm)
class FakeStreamDriver:
    def __init__(self):
        self.log = []
        self.hdrs = []

    def waveInOpen(self, *a):
        self.log.append("open")
        return 0

    def waveInPrepareHeader(self, h, p, s):
        self.log.append("prepare")
        return 0

    def waveInAddBuffer(self, h, p, s):
        self.log.append("add")
        self.hdrs.append(p._obj)
        return 0

    def waveInStart(self, h):
        self.log.append("start")
        return 0

    def waveInStop(self, h):
        self.log.append("stop")
        return 0

    def waveInReset(self, h):
        self.log.append("reset")
        return 0

    def waveInUnprepareHeader(self, h, p, s):
        self.log.append("unprepare")
        return 0

    def waveInClose(self, h):
        self.log.append("close")
        return 0


def test_wavein_stream_rotates_buffers_and_tears_down():
    drv = FakeStreamDriver()
    st = wam.WaveInStream(sample_rate=16000, block_ms=50, n_buffers=3, winmm=drv)
    assert st.open()["ok"]
    h = st._hdrs[1]
    ctypes.memmove(st._bufs[1], b"\x01\x00" * 10, 20)
    h.dwBytesRecorded = 20
    h.dwFlags |= wam.WHDR_DONE
    blocks = st.read_ready()
    assert blocks == [b"\x01\x00" * 10] and drv.log.count("add") == 4
    st.close()
    assert drv.log[-6:] == ["stop", "reset", "unprepare", "unprepare", "unprepare", "close"]


# ------------------------------------------------------------------------------------- self-heal
class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def test_self_heal_bounded_steps_cooldown_and_no_oscillation():
    clk = Clock()
    gain = {"db": 0.0}
    tw = MixAutoTweaker(lambda step: gain.__setitem__("db", gain["db"] + step) or {"ok": True}, target_db=-1.0, clock=clk)
    source_tp = 2.3  # hot master: +2.3 dBTP before any correction
    steps = []
    for i in range(60):
        clk.t = i * 0.5
        measured = source_tp + gain["db"] + (0.05 if i % 2 else -0.05)  # small meter flutter
        r = tw.observe(measured)
        if r["changed"]:
            steps.append((clk.t, r["step_db"]))
    assert all(-1.0 <= s <= 0 for _, s in steps)
    assert all(b - a >= 2.0 for (a, _), (b, _) in zip(steps, steps[1:]))
    final = source_tp + gain["db"]
    assert -1.6 <= final <= -0.5 + 1e-9  # settled inside the dead-band, no hunting
    n_before = len(steps)
    for i in range(60, 80):
        clk.t = i * 0.5
        tw.observe(source_tp + gain["db"] + (0.05 if i % 2 else -0.05))
    assert len(tw.history) == n_before  # stable afterwards
    assert tw.observe(float("nan"))["changed"] is False and tw.observe(float("inf"))["changed"] is False


def test_self_heal_never_raises_gain_and_respects_total_limit():
    clk = Clock()
    applied = []
    tw = MixAutoTweaker(lambda s: applied.append(s) or {"ok": True}, max_total_db=2.5, clock=clk)
    for i in range(20):
        clk.t = i * 3
        tw.observe(6.0)  # never gets quieter (meter stuck): must stop at the cumulative limit
    assert sum(applied) == pytest.approx(-2.5) and all(s < 0 for s in applied)
    assert tw.observe(-30.0)["changed"] is False
    with pytest.raises(ValueError):
        MixAutoTweaker(lambda s: {"ok": True}, max_step_db=3.0)
    with pytest.raises(ValueError):
        MixAutoTweaker(lambda s: {"ok": True}, cooldown_s=0.5)


# ------------------------------------------------------------------------------------- escalation
def test_escalation_packet_fits_budget_even_with_huge_inputs():
    big_state = {k: 1.123456 for k in ("connected", "playing", "recording", "tempo", "meter", "track", "pattern", "peak_db")}
    big_state.update({f"junk{i}": "x" * 500 for i in range(50)})
    coach = {"timing": {"ok": True, "offset_ms": 35.2, "rushing_bars": list(range(100)), "dragging_bars": []},
             "pitch": {"ok": True, "mean_cents": 30.1}, "plan": {"primary": "newtime"}}
    pkt = build_escalation_packet("please " * 2000 + "write strings for this", state=big_state,
                                  metrics={"integrated_lufs": -9.87654, "true_peak_dbtp": float("inf")}, coach=coach, hint="h" * 1000)
    assert pkt["tokens_est"] <= TOKEN_BUDGET and estimate_tokens(pkt) <= TOKEN_BUDGET
    assert "junk0" not in json.dumps(pkt) and pkt["v"] == 1
    small = build_escalation_packet("make a sad lofi progression", state={"tempo": 84.0, "recording": False})
    assert small["fl"]["tempo"] == 84.0 and small["tokens_est"] < 120


def test_router_escalation_includes_packet():
    br = FLBridge(sender=lambda p, d: {"ok": True}, port_lister=lambda: {"inputs": [], "outputs": []})
    rt = RealtimeStudioAssistant(br, brief_fn=lambda: {"ready": True, "next_fix": ""})
    r = rt.handle_utterance("zyxwvut write me a surreal poem about mars")
    assert r["escalate_to_ai"] is True and r["escalation_packet"]["tokens_est"] <= TOKEN_BUDGET


def test_state_question_from_live_telemetry(monkeypatch):
    from _fakefl import wired

    d, fl, link = wired(monkeypatch)
    d.ping()
    rt = RealtimeStudioAssistant(d, brief_fn=lambda: {"ready": True, "next_fix": ""})
    r = rt.handle_utterance("what's the tempo")
    assert r["intent"] == "state" and "128" in r["reply"] and "4/4" in r["reply"]
    r2 = RealtimeStudioAssistant(FLBridge(sender=lambda p, d: {"ok": True}, port_lister=lambda: {"inputs": [], "outputs": []}),
                                 brief_fn=lambda: {"ready": True, "next_fix": ""}).handle_utterance("tempo")
    assert r2["intent"] == "state" and r2["ok"] is False
