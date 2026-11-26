"""Phase 5 — drum masks, chords/melodies, pure-Python .mid writer/reader, BPM-synced note streaming."""

from __future__ import annotations

from pathlib import Path

import pytest
from _fakefl import wired

from fl_assistant import sysex as sx
from fl_assistant.midi_builder import (
    NoteEvent,
    NoteStreamer,
    bass_808,
    build_midi_bytes,
    chord_notes,
    drum_pattern_events,
    melody,
    note_number,
    parse_step_pattern,
    progression,
    read_midi,
    write_midi,
)


@pytest.mark.parametrize("name,n", [("C4", 60), ("A4", 69), ("F#3", 54), ("Bb2", 46), ("C-1", 0), ("G9", 127)])
def test_note_numbers(name, n):
    assert note_number(name) == n


def test_bad_notes():
    for bad in ("H4", "C10", "x", "C#"):
        with pytest.raises(ValueError):
            note_number(bad)


@pytest.mark.parametrize("sym,notes", [("C", [60, 64, 67]), ("Am", [69, 72, 76]), ("G7", [67, 71, 74, 77]),
                                       ("Fmaj7", [65, 69, 72, 76]), ("Dsus4", [62, 67, 69]), ("C/E", [52, 60, 64, 67])])
def test_chords(sym, notes):
    assert chord_notes(sym) == notes


def test_progression_and_melody_timing():
    ev = progression("C G Am F", beats_per_chord=2)
    assert len(ev) == 12 and ev[-1].start_beat == 6.0 and ev[-1].duration_beats == 2.0
    m = melody("C4:1 E4:0.5 r:0.5 G4:2")
    assert [(e.note, e.start_beat, e.duration_beats) for e in m] == [(60, 0.0, 1.0), (64, 1.0, 0.5), (67, 2.0, 2.0)]
    with pytest.raises(ValueError):
        chord_notes("Cxyz")


def test_step_patterns_and_drum_events():
    steps, bits, vel = parse_step_pattern("X...x...|o...x...")
    assert steps == 16 and bits[:5] == [1, 0, 0, 0, 1] and vel[0] == 127 and vel[8] == 60
    ev = drum_pattern_events({"kick": "x...x...x...x...", "snare": "....x.......x..."}, bars=2)
    kicks = [e for e in ev if e.note == 36]
    assert len(kicks) == 8 and kicks[-1].start_beat == 7.0 and all(e.channel == 10 for e in ev)
    with pytest.raises(ValueError):
        parse_step_pattern("x" * 65)
    with pytest.raises(ValueError):
        parse_step_pattern("x?x")


def test_808_line_holds_until_next_hit():
    ev = bass_808("C F", pattern="x...x...........")
    assert [(e.note, e.start_beat, e.duration_beats) for e in ev] == [(24, 0.0, 1.0), (24, 1.0, 3.0), (29, 4.0, 1.0), (29, 5.0, 3.0)]


def test_mid_roundtrip_multitrack(tmp_path):
    tracks = [
        {"name": "Chords", "events": progression("C G Am F", 4, channel=1)},
        {"name": "Melody", "events": melody("E4:1 G4:1 A4:2 G4:4", channel=2)},
        {"name": "Drums", "events": drum_pattern_events({"kick": "x...x...x...x..."}, channel=10)},
    ]
    r = write_midi("my idea", tracks, bpm=96, meter="6/8", folder=tmp_path / "exports")
    assert r["ok"] and r["path"].endswith("my idea.mid") and r["notes"] == 12 + 4 + 4
    back = read_midi(Path(r["path"]))
    assert back["format"] == 1 and back["ppq"] == 480 and back["bpm"] == pytest.approx(96, abs=0.01) and back["meter"] == "6/8"
    assert [t["name"] for t in back["tracks"][1:]] == ["Chords", "Melody", "Drums"]
    mel = back["tracks"][2]["notes"]
    assert [(n["note"], n["start_beat"], n["duration_beats"], n["channel"]) for n in mel] == [
        (64, 0.0, 1.0, 2), (67, 1.0, 1.0, 2), (69, 2.0, 2.0, 2), (67, 4.0, 4.0, 2)]


def test_repeated_same_note_does_not_overlap():
    data = build_midi_bytes([{"name": "t", "events": [NoteEvent(0, 1, 60), NoteEvent(1, 1, 60)]}])
    notes = read_midi(data)["tracks"][1]["notes"]
    assert [(n["start_beat"], n["duration_beats"]) for n in notes] == [(0.0, 1.0), (1.0, 1.0)]


def test_export_default_folder_and_safety(tmp_path):
    r = write_midi("beat", [{"name": "x", "events": melody("C4:1")}])
    assert r["ok"] and Path(r["path"]).parent == tmp_path / "_fla_data" / "exports"
    blocked = write_midi("beat", [{"name": "x", "events": melody("C4:1")}], folder=tmp_path / "Program Files" / "Image-Line" / "FL Studio")
    assert blocked["ok"] is False and blocked["code"] == "FL_FILES_RESTRICTED"
    assert not (tmp_path / "Program Files").exists()
    user = write_midi("beat", [{"name": "x", "events": melody("C4:1")}], folder=tmp_path / "Documents" / "Image-Line" / "FL Studio" / "Projects")
    assert user["ok"] is True  # FL user folders are writable under the current policy
    assert write_midi("../../evil", [{"name": "x", "events": melody("C4:1")}])["ok"] is True  # path parts stripped
    assert write_midi("bad*name", [{"name": "x", "events": []}])["code"] == "INVALID_FILENAME"
    assert write_midi("x", [{"name": "x", "events": melody("C4:1")}], bpm=float("nan"))["code"] == "INVALID_VALUE"


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1e-6  # every read advances a little, like a real high-resolution clock
        return self.t

    def sleep(self, d):
        self.t += max(1e-5, d)  # a real perf_counter always advances while the streamer spin-waits


def test_note_streamer_schedule_is_bpm_synced_and_cleans_up():
    clk = FakeClock()
    sent = []

    def send(d):
        sent.append((round(clk.t, 6), d))
        clk.t += 0.0001  # driver cost
        return {"ok": True}

    st = NoteStreamer(send, bpm=120, clock=clk, sleep=clk.sleep)
    res = st.play(melody("C4:1 D4:1", channel=3))
    assert res["ok"] and res["messages"] == 4 and res["max_jitter_ms"] < 0.5
    assert [t for t, _ in sent[:4]] == pytest.approx([0.0, 0.5, 0.5, 1.0], abs=0.002)
    assert sent[0][1] == 0x92 | (60 << 8) | (100 << 16) and sent[1][1] == 0x82 | (60 << 8)  # note-off before next note-on
    assert sent[-1][1] == 0xB2 | (123 << 8)  # All Notes Off on channel 3
    with pytest.raises(ValueError):
        st.schedule([NoteEvent(0, 1, 60, 100, 16)])


def test_streaming_through_daemon_reaches_fl_as_passthrough(monkeypatch):
    d, fl, link = wired(monkeypatch)
    clk = FakeClock()
    res = NoteStreamer(d.send_short_raw, bpm=140, clock=clk, sleep=clk.sleep).play(progression("Am", 1, channel=1))
    assert res["ok"] and len(link.sent_short) == 7  # 3 on + 3 off + all-notes-off


def test_drum_mask_frame_reaches_setgridbit(monkeypatch):
    d, fl, link = wired(monkeypatch)
    _, bits, vel = parse_step_pattern("x...x...x...x...")
    assert d.set_grid(5, bits, vel)["ok"]
    assert [fl.grid[(5, i)] for i in range(16)] == bits
    frame = sx.decode_frame(link.sent_sysex[-1])
    assert frame.cmd == sx.GRID_SET and sx.parse_grid_set(frame.payload)["bits"] == bits
