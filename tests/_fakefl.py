"""Test harness: the REAL device_FLAssistant.py running on fake FL Studio modules, wired to a Pitcherd.

Host -> FL: Pitcherd.send_sysex/send_short -> script.OnSysEx / OnMidiMsg (synchronous)
FL -> Host: script device.midiOutSysex(frame) -> Pitcherd.feed_sysex(frame)
"""

from __future__ import annotations

import math
import types
from typing import Any

from fl_assistant.fl_script import device_FLAssistant as script
from fl_assistant.pitcherd import Pitcherd


class FakeFL:
    def __init__(self, monkeypatch: Any, *, v2_output: bool = True, plugin_api: bool = True, display_api: bool = True,
                 step_params: bool = True, nudge_api: bool = True) -> None:
        self.calls: list[tuple] = []
        self.out_frames: list[bytes] = []
        self.sink = None  # set to a callable(bytes) to receive FL -> host SysEx
        self.playing = False
        self.recording = False
        self.tempo = 128.0
        self.ppq, self.ppb = 96, 384
        self.grid: dict[tuple[int, int], int] = {}
        self.step_params: dict[tuple[int, int, int, int], int] = {}
        self.vol: dict[int, float] = {t: 0.8 for t in range(126)}
        self.pattern = 1
        # plugin slots: (index, slot) -> {"name", "names", "values"}
        self.slots: dict[tuple[int, int], dict[str, Any]] = {}
        fl = self

        transport = types.SimpleNamespace(
            isPlaying=lambda: fl.playing, isRecording=lambda: fl.recording,
            start=lambda: (fl.calls.append(("start",)), setattr(fl, "playing", True)),
            stop=lambda: (fl.calls.append(("stop",)), setattr(fl, "playing", False)),
            record=lambda: (fl.calls.append(("record",)), setattr(fl, "recording", not fl.recording)),
            setLoopMode=lambda: fl.calls.append(("loop_mode",)), getLoopMode=lambda: 0,
            globalTransport=lambda cmd, val: fl.calls.append(("global", cmd, val)),
            setSongPos=lambda p: fl.calls.append(("song_pos", p)), getSongPos=lambda: 0.0,
        )

        def get_vol(t: int, mode: int = 0) -> float:
            n = fl.vol[t]
            return 40.0 * math.log10(max(n, 1e-6) / 0.8) if mode == 1 else n

        mixer = types.SimpleNamespace(
            trackCount=lambda: 126, setTrackNumber=lambda t: fl.calls.append(("select_track", t)),
            isTrackArmed=lambda t: False, armTrack=lambda t: fl.calls.append(("arm", t)),
            isTrackMuted=lambda t: False, muteTrack=lambda t: fl.calls.append(("mute", t)),
            isTrackSolo=lambda t: False, soloTrack=lambda t: fl.calls.append(("solo", t)),
            setTrackVolume=lambda t, v: fl.vol.__setitem__(t, v), setTrackPan=lambda t, p: fl.calls.append(("pan", t, p)),
            setRouteTo=lambda s, d, v, u: fl.calls.append(("route", s, d, v)), getTrackPeaks=lambda t, m: 0.25,
            getCurrentTempo=lambda: fl.tempo * 1000,
        )
        if nudge_api:
            mixer.getTrackVolume = get_vol
        channels = types.SimpleNamespace(
            channelCount=lambda: 16, selectOneChannel=lambda c: fl.calls.append(("select_ch", c)),
            muteChannel=lambda c, v: fl.calls.append(("mute_ch", c, v)), soloChannel=lambda c, v: fl.calls.append(("solo_ch", c, v)),
            setChannelVolume=lambda c, v: fl.calls.append(("vol_ch", c, v)), setChannelPan=lambda c, p: None,
            setGridBit=lambda c, i, v: fl.grid.__setitem__((c, i), v),
        )
        if step_params:
            channels.setStepParameterByIndex = lambda c, pat, step, param, val: fl.step_params.__setitem__((c, pat, step, param), val)
        patterns = types.SimpleNamespace(patternNumber=lambda: fl.pattern, jumpToPattern=lambda p: setattr(fl, "pattern", p))

        def slot(i: int, s: int) -> dict[str, Any]:
            return fl.slots[(i, s)]

        plugins = types.SimpleNamespace(
            isValid=lambda i, s: (i, s) in fl.slots,
            setParamValue=lambda v, p, i, s: slot(i, s)["values"].__setitem__(p, float(v)),
            getParamValue=lambda p, i, s: slot(i, s)["values"].get(p, 0.0),
        )
        if plugin_api:
            plugins.getPluginName = lambda i, s: slot(i, s)["name"]
            plugins.getParamCount = lambda i, s: len(slot(i, s)["names"])
            plugins.getParamName = lambda p, i, s: slot(i, s)["names"][p]
        if display_api:
            plugins.getParamValueString = lambda p, i, s: slot(i, s)["fmt"](p, slot(i, s)["values"].get(p, 0.0))
        general = types.SimpleNamespace(getRecPPQ=lambda: fl.ppq, getRecPPB=lambda: fl.ppb, undo=lambda: fl.calls.append(("undo",)))
        ui = types.SimpleNamespace(setHintMsg=lambda m: None, isMetronomeEnabled=lambda: True, isPrecountEnabled=lambda: False)
        midi = types.SimpleNamespace(PEAK_L=0, PEAK_R=1, PEAK_LR=2, pVelocity=1)
        device = types.SimpleNamespace(midiOutSysex=self._from_fl) if v2_output else types.SimpleNamespace()

        for name, mod in dict(transport=transport, mixer=mixer, channels=channels, patterns=patterns, plugins=plugins,
                              general=general, ui=ui, midi=midi, device=device).items():
            monkeypatch.setattr(script, name, mod)
        monkeypatch.setattr(script, "_state", {"track": 1, "route_dest": 0, "slot": 0, "param_idx": 0, "channel": 0})
        monkeypatch.setattr(script, "_telemetry", {"last_payload": None, "last_time": -1e9})
        self.mixer = mixer

    def _from_fl(self, data: Any) -> None:
        b = bytes(data)
        self.out_frames.append(b)
        if self.sink is not None:
            self.sink(b)

    def add_plugin(self, index: int, slot: int, name: str, names: list[str], fmt: Any) -> None:
        self.slots[(index, slot)] = {"name": name, "names": names, "values": {i: 0.5 for i in range(len(names))}, "fmt": fmt}


class LoopLink:
    """Pitcherd link that talks directly to the script (no MIDI driver)."""

    def __init__(self, fl: FakeFL, deliver_replies: bool = True) -> None:
        self.fl = fl
        self.sent_sysex: list[bytes] = []
        self.sent_short: list[int] = []
        self.deliver = deliver_replies

    def send_sysex(self, data: bytes) -> dict[str, Any]:
        self.sent_sysex.append(bytes(data))
        evt = types.SimpleNamespace(sysex=bytes(data), handled=False)
        script.OnSysEx(evt)
        return {"ok": True}

    def send_short(self, dword: int) -> dict[str, Any]:
        self.sent_short.append(dword)
        evt = types.SimpleNamespace(status=dword & 0xFF, data1=(dword >> 8) & 0x7F, data2=(dword >> 16) & 0x7F, handled=False)
        script.OnMidiMsg(evt)
        return {"ok": True, "handled": evt.handled}

    def close(self) -> None:
        pass


def wired(monkeypatch: Any, **opts: Any) -> tuple[Pitcherd, FakeFL, LoopLink]:
    fl = FakeFL(monkeypatch, **opts)
    link = LoopLink(fl)
    d = Pitcherd(link=link, ack_timeout=0.2)
    fl.sink = d.feed_sysex
    return d, fl, link
