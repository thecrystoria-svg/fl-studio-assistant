"""Phase 1 — SysEx v2 codec, host/script parity, pitcherd ACK/NACK, telemetry, winmm midiIn/out, ports, IPC."""

from __future__ import annotations

import ctypes
import json
import random
import socket
import types

import pytest
from _fakefl import FakeFL, LoopLink, wired

from fl_assistant import sysex as sx
from fl_assistant.bridge import CC_MAP
from fl_assistant.doctor import find_fla_ports, find_virtual_midi_ports
from fl_assistant.fl_script import device_FLAssistant as script
from fl_assistant.midi_io import MHDR_DONE, MIDIHDR, MIM_DATA, MIM_LONGDATA, MidiInPort, MidiOutPort
from fl_assistant.pitcherd import PitcherClient, Pitcherd, get_daemon, reset_daemon_for_tests

RNG = random.Random(1234)


# ------------------------------------------------------------------------------------- codec
@pytest.mark.parametrize("n", [0, 1, 6, 7, 8, 13, 14, 15, 100, 255])
def test_pack7_roundtrip_and_7bit_clean(n):
    data = bytes(RNG.randrange(256) for _ in range(n))
    packed = sx.pack7(data)
    assert all(b < 0x80 for b in packed)
    assert sx.unpack7(packed) == data
    assert bytes(script.sx_pack7(data)) == packed
    assert script.sx_unpack7(packed) == data


def test_frame_layout_and_checksum():
    f = sx.encode_frame(5, sx.CC_BATCH, bytes([20, 127]))
    assert f[:4] == b"\xf0\x7d\x46\x4c" and f[4] == 2 and f[5] == 5 and f[6] == sx.CC_BATCH and f[-1] == 0xF7
    assert all(b < 0x80 for b in f[1:-1])
    d = sx.decode_frame(f)
    assert (d.seq, d.cmd, d.payload) == (5, sx.CC_BATCH, bytes([20, 127]))
    bad = bytearray(f)
    bad[-2] ^= 0x01
    with pytest.raises(sx.SysExError):
        sx.decode_frame(bytes(bad))
    with pytest.raises(sx.SysExError):
        sx.encode_frame(128, 1)


def test_host_and_script_codecs_are_byte_identical():
    for _ in range(200):
        seq, cmd = RNG.randrange(128), RNG.randrange(128)
        payload = bytes(RNG.randrange(256) for _ in range(RNG.randrange(60)))
        host = sx.encode_frame(seq, cmd, payload)
        assert script.sx_encode(seq, cmd, payload) == host
        assert script.sx_decode(host) == (seq, cmd, payload)
        assert sx.decode_frame(script.sx_encode(seq, cmd, payload)).payload == payload


def test_state_payload_parity():
    st = {"playing": True, "recording": True, "metronome": False, "count_in": True, "song_mode": True, "loop_record": True,
          "track": 7, "channel": 3, "pattern": 300, "tempo": 97.125, "meter_num": 7, "meter_den": 8,
          "peak_l": 0.5, "peak_r": 1.25, "song_pos": 0.333}
    host = sx.encode_state(st)
    assert host[:16] == script.encode_state(st)[:16]
    out = sx.decode_state(script.encode_state(st))
    assert out["tempo"] == 97.125 and out["pattern"] == 300 and out["meter_num"] == 7 and out["recording"] is True
    assert abs(out["peak_r"] - 1.25) < 1e-4 and abs(out["song_pos"] - 0.333) < 1e-4


def test_stream_parser_reassembles_split_frames_and_ignores_foreign():
    p = sx.StreamParser()
    f1 = sx.encode_frame(1, sx.ACK, bytes([1, 0]))
    f2 = sx.encode_frame(2, sx.STATE, sx.encode_state({"tempo": 120}))
    v1 = bytes([0xF0, 0x7D, 0x46, 0x4C, 1, 0, 3, 2, 50, 0xF7])  # legacy v1 telemetry
    other = bytes([0xF0, 0x41, 0x10, 0x42, 0xF7])
    stream = other + f1 + v1 + f2
    got = []
    for i in range(0, len(stream), 3):
        got += p.feed(stream[i : i + 3])
    assert [g.cmd for g in got] == [sx.ACK, sx.STATE]
    corrupt = bytearray(f1)
    corrupt[-2] ^= 1
    assert p.feed(bytes(corrupt)) == [] and p.errors == 1


def test_grid_payload_roundtrip():
    bits = [1, 0, 0, 1] * 4
    vel = [127 if b else 0 for b in bits]
    d = sx.parse_grid_set(sx.grid_set(9, bits, 3, vel))
    assert d == {"channel": 9, "pattern": 3, "steps": 16, "bits": bits, "velocities": vel}
    with pytest.raises(sx.SysExError):
        sx.grid_set(9, [], 0)


# ------------------------------------------------------------------------------------- pitcherd <-> real script
def test_ping_ack_sets_v2_and_rtt(monkeypatch):
    d, fl, link = wired(monkeypatch)
    r = d.ping()
    assert r["ok"] is True and r["rtt_ms"] >= 0 and r["script_version"] == 2
    assert d.v2 is True
    st = d.get_state()["state"]
    assert st["connected"] is True and st["protocol"] == "sysex_v2" and st["tempo"] == 128.0 and st["meter"] == "4/4"


def test_v2_transport_is_one_atomic_frame_with_ack(monkeypatch):
    d, fl, link = wired(monkeypatch)
    d.ping()
    link.sent_sysex.clear()
    r = d.mixer_action(3, "volume", 0.5)
    assert r["ok"] is True and r["via"] == "sysex_v2" and r["ccs"] == 2
    assert len(link.sent_sysex) == 1 and link.sent_short == []
    assert sx.decode_frame(link.sent_sysex[0]).cmd == sx.CC_BATCH
    assert fl.vol[3] == round(64 / 127.0, 4)


def test_phase0_rules_still_apply_through_daemon(monkeypatch):
    d, fl, link = wired(monkeypatch)
    d.ping()
    link.sent_sysex.clear()
    assert d.transport_action("record")["code"] == "CONFIRMATION_REQUIRED"
    assert d.transport_action("undo")["code"] == "CONFIRMATION_REQUIRED"
    assert d.transport_action("save")["code"] == "CONFIRMATION_REQUIRED"
    assert d.transport_action("play", enabled=False)["code"] == "INVALID_ACTION"
    assert d.mixer_action(1, "volume", float("nan"))["code"] == "INVALID_VALUE"
    assert link.sent_sysex == [] and link.sent_short == []
    assert d.transport_action("record", confirmed=True)["ok"] is True
    assert fl.recording is True
    assert d.transport_action("save", confirmed=True)["ok"] is True
    assert any(c[0] == "global" for c in fl.calls)


def test_cc_v1_fallback_when_script_does_not_answer(monkeypatch):
    d, fl, link = wired(monkeypatch, v2_output=False)  # FL has no output port selected
    assert d.ping()["code"] == "NO_ACK"
    r = d.transport_action("play")
    assert r["ok"] is True and r["via"] == "cc_v1"
    assert fl.playing is True and len(link.sent_short) == 1


def test_nack_for_unknown_command_and_bad_payload(monkeypatch):
    d, fl, link = wired(monkeypatch)
    r = d.request(0x55)
    assert r["ok"] is False and r["code"] == "UNKNOWN_CMD"
    r = d.request(sx.CC_BATCH, bytes([99, 1]))
    assert r["ok"] is False and r["code"] == "UNHANDLED_CC"
    assert d.state.snapshot().last_nack["code"] == "UNHANDLED_CC"


def test_seq_matching_ignores_stale_replies(monkeypatch):
    d, fl, link = wired(monkeypatch)
    stale = sx.encode_frame(99, sx.ACK, bytes([sx.PING, 2]))
    d.feed_sysex(stale)  # nobody waiting on seq 99: must not confuse later requests
    assert d.ping()["ok"] is True


def test_set_param_exact_16bit_and_any_index(monkeypatch):
    d, fl, link = wired(monkeypatch)
    fl.add_plugin(2, 1, "Fruity Limiter", [f"p{i}" for i in range(300)], lambda p, v: f"{v:.3f}")
    d.ping()
    r = d.set_plugin_param(2, 1, 250, 0.123456)
    assert r["ok"] is True and r["via"] == "sysex_v2"
    assert abs(fl.slots[(2, 1)]["values"][250] - 0.123456) < 2e-5
    assert d.set_param_exact("mixer", 2, 5, 3, 0.5)["code"] == "NO_PLUGIN"


def test_plugin_dump_pages_through_all_params(monkeypatch):
    d, fl, link = wired(monkeypatch)
    names = [f"Band {i // 3 + 1} {['freq', 'level', 'width'][i % 3]}" for i in range(21)]
    fl.add_plugin(4, 0, "Fruity parametric EQ 2", names, lambda p, v: "x")
    r = d.plugin_dump("mixer", 4, 0)
    assert r["ok"] is True and r["plugin"] == "Fruity parametric EQ 2" and r["param_count"] == 21
    assert [p["name"] for p in r["params"]] == names


def test_plugin_dump_reports_missing_api(monkeypatch):
    d, fl, link = wired(monkeypatch, plugin_api=False)
    fl.add_plugin(4, 0, "X", ["a"], lambda p, v: "x")
    r = d.plugin_dump("mixer", 4, 0)
    assert r["ok"] is False and r["code"] == "API_UNAVAILABLE"


def test_probe_restores_original_value(monkeypatch):
    d, fl, link = wired(monkeypatch)
    fl.add_plugin(4, 0, "EQ", ["Band 1 freq"], lambda p, v: f"{20 * (1000 ** v):.0f} Hz")
    fl.slots[(4, 0)]["values"][0] = 0.42
    r = d.probe_param("mixer", 4, 0, 0, 1.0)
    assert r["ok"] is True and r["display"] == "20000 Hz"
    assert fl.slots[(4, 0)]["values"][0] == 0.42


def test_grid_set_writes_bits_and_velocities(monkeypatch):
    d, fl, link = wired(monkeypatch)
    bits = [1, 0, 0, 0] * 4
    r = d.set_grid(2, bits, [110 if b else 0 for b in bits], 0)
    assert r["ok"] is True and r["velocities_applied"] is True
    assert [fl.grid[(2, i)] for i in range(16)] == bits
    assert fl.step_params[(2, 1, 4, 1)] == 110


def test_grid_without_step_param_api_still_sets_bits(monkeypatch):
    d, fl, link = wired(monkeypatch, step_params=False)
    r = d.set_grid(0, [1, 1, 0, 0], [100, 90, 0, 0])
    assert r["ok"] is True and r["velocities_applied"] is False
    assert fl.grid[(0, 0)] == 1 and fl.grid[(0, 2)] == 0


def test_mixer_nudge_db_is_bounded_and_exact(monkeypatch):
    d, fl, link = wired(monkeypatch)
    r = d.nudge_mixer_db(5, -0.75)
    assert r["ok"] is True and r["delta_db"] == -0.75
    assert abs(fl.mixer.getTrackVolume(5, 1) - (-0.75)) < 0.01
    r = d.nudge_mixer_db(5, -9.0)  # clamped to -1 dB per command
    assert abs(fl.mixer.getTrackVolume(5, 1) - (-1.75)) < 0.01
    assert d.nudge_mixer_db(5, float("nan"))["code"] == "INVALID_VALUE"


def test_mixer_nudge_needs_api(monkeypatch):
    d, fl, link = wired(monkeypatch, nudge_api=False)
    assert d.nudge_mixer_db(1, -0.5)["code"] == "API_UNAVAILABLE"


def test_replay_is_one_batch(monkeypatch):
    d, fl, link = wired(monkeypatch)
    d.ping()
    link.sent_sysex.clear()
    r = d.replay()
    assert r["ok"] is True and r["via"] == "sysex_v2" and len(link.sent_sysex) == 1
    assert ("song_pos", 0.0) in fl.calls and fl.playing is True


def test_raw_notes_reject_control_channel(monkeypatch):
    d, fl, link = wired(monkeypatch)
    assert d.send_short_raw(0x9F | (60 << 8) | (100 << 16))["code"] == "RESERVED_CHANNEL"
    r = d.send_short_raw(0x90 | (60 << 8) | (100 << 16))
    assert r["ok"] is True and r["handled"] is False  # FL routes channel-1 notes to the selected channel


# ------------------------------------------------------------------------------------- script telemetry
def test_onidle_rate_limit_and_change_detection(monkeypatch):
    fl = FakeFL(monkeypatch)
    t = {"now": 100.0}
    monkeypatch.setattr(script, "_now", lambda: t["now"])
    script.OnIdle()
    assert len(fl.out_frames) == 1
    t["now"] += 0.05
    fl.playing = True
    script.OnIdle()
    assert len(fl.out_frames) == 1  # < 100 ms: rate limited even though state changed
    t["now"] += 0.06
    script.OnIdle()
    assert len(fl.out_frames) == 2  # change now emitted
    t["now"] += 0.5
    script.OnIdle()
    assert len(fl.out_frames) == 2  # unchanged, before keep-alive
    t["now"] += 2.0
    script.OnIdle()
    assert len(fl.out_frames) == 3  # keep-alive
    st = sx.decode_state(sx.decode_frame(fl.out_frames[-1]).payload)
    assert st["playing"] is True and st["metronome"] is True


def test_script_ignores_foreign_sysex_and_passes_notes(monkeypatch):
    fl = FakeFL(monkeypatch)
    evt = types.SimpleNamespace(sysex=bytes([0xF0, 0x41, 0x10, 0xF7]), handled=False)
    script.OnSysEx(evt)
    assert evt.handled is False and fl.out_frames == []
    for status in (0x90, 0x80, 0x9E, 0xB0):
        e = types.SimpleNamespace(status=status, data1=60, data2=100, handled=True)
        script.OnMidiMsg(e)
        assert e.handled is False


def test_script_handler_exception_becomes_nack(monkeypatch):
    d, fl, link = wired(monkeypatch)
    fl.add_plugin(1, 0, "X", ["a"], lambda p, v: 1 / 0)
    r = d.probe_param("mixer", 1, 0, 0, 0.5)
    assert r["ok"] is False and r["code"] == "SCRIPT_EXCEPTION"


# ------------------------------------------------------------------------------------- winmm midiIn / midiOut (fake driver)
class FakeMidiDriver:
    def __init__(self, fail: dict[str, int] | None = None) -> None:
        self.log: list[str] = []
        self.fail = fail or {}
        self.queued: set[int] = set()
        self.prepared: set[int] = set()
        self.started = False
        self.closing_adds = 0
        self.closed = False

    def midiInOpen(self, ph, port, cb, inst, flags):
        self.log.append("open")
        return self.fail.get("open", 0)

    def midiInPrepareHeader(self, h, p, size):
        self.log.append("prepare")
        self.prepared.add(ctypes.addressof(p._obj))
        return self.fail.get("prepare", 0)

    def midiInAddBuffer(self, h, p, size):
        if self.closed or "reset" in self.log:
            self.closing_adds += 1
        self.log.append("add")
        self.queued.add(ctypes.addressof(p._obj))
        return 0

    def midiInStart(self, h):
        self.log.append("start")
        self.started = True
        return 0

    def midiInStop(self, h):
        self.log.append("stop")
        return 0

    def midiInReset(self, h):
        self.log.append("reset")
        self.queued.clear()
        return 0

    def midiInUnprepareHeader(self, h, p, size):
        self.log.append("unprepare")
        if ctypes.addressof(p._obj) in self.queued:
            return 65
        self.prepared.discard(ctypes.addressof(p._obj))
        return 0

    def midiInClose(self, h):
        self.log.append("close")
        self.closed = True
        return 0 if not self.prepared else 65

    # midiOut
    def midiOutOpen(self, ph, port, cb, inst, flags):
        self.log.append("out_open")
        return 0

    def midiOutShortMsg(self, h, dword):
        self.log.append(f"short:{dword:06x}")
        return 0

    def midiOutPrepareHeader(self, h, p, size):
        self.log.append("out_prepare")
        return 0

    def midiOutLongMsg(self, h, p, size):
        self.log.append("out_long:" + ctypes.string_at(p._obj.lpData, p._obj.dwBufferLength).hex())
        p._obj.dwFlags |= MHDR_DONE
        return 0

    def midiOutUnprepareHeader(self, h, p, size):
        self.log.append("out_unprepare")
        return 0

    def midiOutReset(self, h):
        self.log.append("out_reset")
        return 0

    def midiOutClose(self, h):
        self.log.append("out_close")
        return 0


def _deliver(port: MidiInPort, data: bytes, idx: int = 0) -> None:
    hdr = port._hdrs[idx]
    ctypes.memmove(hdr.lpData, data, len(data))
    hdr.dwBytesRecorded = len(data)
    port._dispatch(None, MIM_LONGDATA, 0, ctypes.addressof(hdr), 0)


def test_midi_in_receives_sysex_requeues_and_tears_down_in_order():
    drv = FakeMidiDriver()
    got: list[bytes] = []
    shorts: list[int] = []
    port = MidiInPort(3, got.append, lambda m, t: shorts.append(m), winmm=drv, n_buffers=4, buffer_size=256)
    assert port.open()["ok"] is True
    assert drv.log == ["open"] + ["prepare", "add"] * 4 + ["start"]
    frame = sx.encode_frame(1, sx.ACK, bytes([1, 0]))
    _deliver(port, frame[:5], 0)  # split across two buffers
    _deliver(port, frame[5:], 1)
    port._dispatch(None, MIM_DATA, 0, 0xF8, 0)
    import time

    deadline = time.time() + 2
    while (not got or not shorts) and time.time() < deadline:
        time.sleep(0.005)
    assert got == [frame] and shorts == [0xF8]
    assert drv.log.count("add") == 6  # both buffers re-queued by the worker (not the driver callback)
    port.close()
    tail = drv.log[drv.log.index("stop"):]
    assert tail[:2] == ["stop", "reset"] and tail.count("unprepare") == 4 and tail[-1] == "close"
    assert drv.closing_adds == 0 and not drv.prepared


def test_midi_in_no_requeue_after_reset_even_if_buffers_return():
    drv = FakeMidiDriver()
    port = MidiInPort(0, lambda b: None, winmm=drv, n_buffers=2, buffer_size=64)
    port.open()
    port._closing = True  # simulate close in progress: driver returns buffers with 0 bytes
    for h in port._hdrs:
        h.dwBytesRecorded = 0
        port._dispatch(None, MIM_LONGDATA, 0, ctypes.addressof(h), 0)
    port._closing = False
    port.close()
    assert drv.closing_adds == 0


def test_midi_in_open_failure_releases_everything():
    drv = FakeMidiDriver(fail={"prepare": 11})
    port = MidiInPort(0, lambda b: None, winmm=drv, n_buffers=3)
    r = port.open()
    assert r["ok"] is False and drv.log[-1] == "close" and not port.is_open


def test_midi_out_sysex_prepare_long_unprepare_and_persistent_handle():
    drv = FakeMidiDriver()
    out = MidiOutPort(1, winmm=drv)
    assert out.open()["ok"] and out.open()["ok"]
    assert drv.log.count("out_open") == 1
    frame = sx.encode_frame(3, sx.PING)
    assert out.send_sysex(frame)["ok"] is True
    assert drv.log[1:] == ["out_prepare", "out_long:" + frame.hex(), "out_unprepare"]
    assert out.send_short(0x7F14BF)["ok"] and out.send_short(2**30)["code"] == "INVALID_MESSAGE"
    assert out.send_sysex(b"\x90\x01")["code"] == "INVALID_SYSEX"
    out.close()
    assert drv.log[-2:] == ["out_reset", "out_close"]


def test_midihdr_layout_is_safe_for_packed_and_natural_sdk_layouts():
    # MMSystem.h may be byte-packed (112 bytes on x64) or naturally aligned (120). Every field this code reads
    # (lpData, dwBufferLength, dwBytesRecorded, dwFlags) sits at the same offset in both, and passing the larger
    # natural size satisfies the driver's "cb >= sizeof(MIDIHDR)" check either way.
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(MIDIHDR) >= 112
        assert (MIDIHDR.lpData.offset, MIDIHDR.dwBufferLength.offset, MIDIHDR.dwBytesRecorded.offset, MIDIHDR.dwFlags.offset) == (0, 8, 12, 24)


# ------------------------------------------------------------------------------------- port discovery
@pytest.mark.parametrize(
    "outs,ins,mode",
    [
        (["FLA-Cmd"], ["FLA-State"], "v2_two_port"),
        (["FLA-Cmd"], [], "one_way"),
        ([], ["FLA-State"], "state_only"),
        (["FLAssistant"], ["FLAssistant"], "v1_single_port"),
        (["Microsoft GS Wavetable Synth"], [], "missing"),
    ],
)
def test_find_fla_ports_modes(outs, ins, mode):
    ports = {"outputs": [{"id": i, "name": n} for i, n in enumerate(outs)], "inputs": [{"id": i, "name": n} for i, n in enumerate(ins)]}
    r = find_fla_ports(ports)
    assert r["mode"] == mode and r["message"]
    if mode != "v2_two_port":
        assert "FLA-State" in r["message"] or "two" in r["message"].lower() or mode == "v2_two_port"


def test_legacy_picker_prefers_cmd_port_and_state_input():
    ports = {"outputs": [{"id": 0, "name": "loopMIDI Port"}, {"id": 1, "name": "FLA-Cmd"}], "inputs": [{"id": 0, "name": "FLA-Cmd"}, {"id": 1, "name": "FLA-State"}]}
    r = find_virtual_midi_ports(ports)
    assert r["out_port"]["id"] == 1 and r["in_port"]["id"] == 1


def test_daemon_without_ports_reports_clearly():
    d = Pitcherd(port_lister=lambda: {"inputs": [], "outputs": []})
    r = d.transport_action("play")
    assert r["ok"] is False and r["code"] == "NO_VIRTUAL_MIDI" and "FLA-Cmd" in r["message"]


# ------------------------------------------------------------------------------------- single owner IPC
def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_first_process_owns_second_is_client(monkeypatch):
    import fl_assistant.pitcherd as P

    monkeypatch.setattr(P, "list_midi_ports", lambda: {"inputs": [], "outputs": []})
    monkeypatch.setattr(P.Pitcherd, "start_heartbeat", lambda self, *a, **k: None)
    port = _free_port()
    owner = get_daemon(port)
    assert isinstance(owner, Pitcherd)
    info = json.loads((P.app_data_dir() / "pitcherd.json").read_text())
    assert info["port"] == port and len(info["token"]) > 20
    reset_daemon_for_tests_keep = P._singleton
    P._singleton = None  # pretend to be a second process
    client = get_daemon(port)
    assert isinstance(client, PitcherClient)
    assert client.get_state()["ok"] is True
    assert client.transport_action("save")["code"] == "CONFIRMATION_REQUIRED"
    assert client.mixer_action(1, "volume", 0.5)["code"] == "NO_VIRTUAL_MIDI"
    bad = PitcherClient(port, "wrong-token")
    assert bad.get_state()["code"] == "BAD_TOKEN"
    assert client._call("close")["code"] == "BAD_METHOD"  # not on the RPC allowlist
    P._singleton = reset_daemon_for_tests_keep
    reset_daemon_for_tests()


def test_proxy_is_lazy_and_embedded_mode(monkeypatch):
    import fl_assistant.pitcherd as P

    calls = {"n": 0}
    real = P.get_daemon

    def counting(*a, **k):
        calls["n"] += 1
        return real(*a, **k)

    monkeypatch.setattr(P, "get_daemon", counting)
    proxy = P.DaemonProxy()
    assert calls["n"] == 0
    assert proxy.get_state()["ok"] is True and calls["n"] == 1


def test_client_unreachable_is_structured():
    c = PitcherClient(_free_port(), "x", timeout=0.5)
    assert c.get_state()["code"] == "PITCHERD_UNREACHABLE"
