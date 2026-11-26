# name=FL Studio AI Assistant
"""Official FL Studio Python MIDI Controller Script for FLAssistant (CC v1 + SysEx v2).

Deploy this file with `python -m fl_assistant.installer` (or the dashboard's Install FL Script) into:
  Documents\\Image-Line\\FL Studio\\Settings\\Hardware\\FLAssistant\\device_FLAssistant.py
Then in FL Studio -> Options -> MIDI Settings (F10):
  1. Input: enable `FLA-Cmd` and set Controller type to `FL Studio AI Assistant`.
  2. Output: select `FLA-State`.
  3. Give the input and the output the SAME Port number (so device.midiOutSysex reaches FLA-State).
Legacy single-port setups (`FLAssistant`) keep working with CC v1 on MIDI channel 16.

Protocol summary (see fl_assistant/sysex.py on the host, which must stay byte-identical):
  F0 7D 46 4C <ver=2> <seq> <cmd> <payload packed 8-to-7> <checksum> F7
Notes on MIDI channels 1-15 are NOT handled here, so FL routes them to the selected channel.
This script never writes files itself; it asks FL to save (CC 29) only when the host sends it after a user confirm.
"""

try:
    import channels  # type: ignore
    import device  # type: ignore
    import general  # type: ignore
    import midi  # type: ignore
    import mixer  # type: ignore
    import patterns  # type: ignore
    import plugins  # type: ignore
    import transport  # type: ignore
    import ui  # type: ignore
except ImportError:
    channels = None
    device = None
    general = None
    midi = None
    mixer = None
    patterns = None
    plugins = None
    transport = None
    ui = None

try:
    import time as _time
except ImportError:  # pragma: no cover
    _time = None

SCRIPT_VERSION = 2
CONTROL_CHANNEL = 15  # 0-indexed: MIDI Channel 16
MIDI_STATUS_CC = 0xB0

# CC map (must stay synchronized with fl_assistant.bridge)
CC_QUERY_STATE = 18
CC_PING = 19
CC_PLAY = 20
CC_STOP = 21
CC_RECORD = 22
CC_LOOP_MODE = 23
CC_METRONOME = 24
CC_COUNT_IN = 25
CC_OVERDUB = 26
CC_LOOP_RECORD = 27
CC_UNDO = 28
CC_SAVE = 29  # only sent by the host after the user explicitly confirmed "save"

CC_MIXER_SELECT_TRACK = 30
CC_MIXER_ARM = 31
CC_MIXER_MUTE = 32
CC_MIXER_SOLO = 33
CC_MIXER_VOLUME = 34
CC_MIXER_PAN = 35
CC_MIXER_ROUTE_DEST = 36
CC_MIXER_ROUTE_TOGGLE = 37

CC_PLUGIN_SLOT = 40
CC_PLUGIN_PARAM_IDX = 41
CC_PLUGIN_PARAM_VAL = 42

CC_SONG_POS = 45
CC_PATTERN_JUMP = 46

CC_CHANNEL_SELECT = 50
CC_CHANNEL_MUTE = 51
CC_CHANNEL_SOLO = 52
CC_CHANNEL_VOLUME = 53
CC_CHANNEL_PAN = 54

# ---------------------------------------------------------------------------------- SysEx v2 constants
SX_HEADER = (0xF0, 0x7D, 0x46, 0x4C)
SX_VERSION = 2
SX_PING = 0x01
SX_ACK = 0x02
SX_NACK = 0x03
SX_CC_BATCH = 0x10
SX_SET_PARAM = 0x11
SX_PLUGIN_DUMP_REQ = 0x12
SX_PARAM_PROBE = 0x13
SX_GRID_SET = 0x14
SX_MIXER_NUDGE_DB = 0x16
SX_STATE = 0x20
SX_PLUGIN_DUMP = 0x22
SX_PARAM_DISPLAY = 0x23
ERR_UNKNOWN_CMD = 1
ERR_BAD_PAYLOAD = 2
ERR_API_UNAVAILABLE = 3
ERR_NO_PLUGIN = 4
ERR_UNHANDLED_CC = 5
ERR_EXCEPTION = 6
SLOT_GENERATOR = 127
TELEMETRY_MIN_INTERVAL = 0.1  # <= 10 Hz
TELEMETRY_KEEPALIVE = 2.0

_state = {
    "track": 1,
    "route_dest": 0,
    "slot": 0,
    "param_idx": 0,
    "channel": 0,
}
_telemetry = {"last_payload": None, "last_time": 0.0}


def _now():
    return _time.monotonic() if _time is not None else 0.0


def _set_hint(text):
    if ui is not None and hasattr(ui, "setHintMsg"):
        ui.setHintMsg(f"[AI Assistant] {text}")


def _fpt(name, default_code):
    return getattr(midi, name, default_code) if midi is not None else default_code


# ---------------------------------------------------------------------------------- SysEx v2 codec (ints only)
def sx_pack7(data):
    out = []
    data = list(data)
    for i in range(0, len(data), 7):
        chunk = data[i : i + 7]
        msb = 0
        for j, b in enumerate(chunk):
            if b & 0x80:
                msb |= 1 << j
        out.append(msb)
        for b in chunk:
            out.append(b & 0x7F)
    return out


def sx_unpack7(data):
    out = []
    data = list(data)
    i = 0
    while i < len(data):
        msb = data[i]
        chunk = data[i + 1 : i + 8]
        if not chunk:
            raise ValueError("dangling group")
        for j, b in enumerate(chunk):
            out.append(b | (0x80 if msb & (1 << j) else 0))
        i += 1 + len(chunk)
    return bytes(out)


def sx_encode(seq, cmd, payload=b""):
    packed = sx_pack7(payload)
    chk = (SX_VERSION + seq + cmd + sum(packed)) & 0x7F
    return bytes(list(SX_HEADER) + [SX_VERSION, seq & 0x7F, cmd & 0x7F] + packed + [chk, 0xF7])


def sx_decode(raw):
    raw = bytes(raw)
    if len(raw) < 9 or tuple(raw[:4]) != SX_HEADER or raw[4] != SX_VERSION or raw[-1] != 0xF7:
        return None
    ver, seq, cmd = raw[4], raw[5], raw[6]
    packed, chk = raw[7:-2], raw[-2]
    if any(b & 0x80 for b in raw[4:-1]) or ((ver + seq + cmd + sum(packed)) & 0x7F) != chk:
        return None
    return seq, cmd, sx_unpack7(packed)


def _u16(v):
    v = max(0, min(0xFFFF, int(v)))
    return bytes([v & 0xFF, (v >> 8) & 0xFF])


def _ru16(b, i):
    return b[i] | (b[i + 1] << 8)


def _str(s, max_len=64):
    data = str(s).encode("utf-8")[:max_len]
    return bytes([len(data)]) + data


def _send_sysex(frame):
    if device is not None and hasattr(device, "midiOutSysex"):
        try:
            device.midiOutSysex(frame)
            return True
        except Exception:
            return False
    return False


def _ack(seq, cmd, flags=0):
    _send_sysex(sx_encode(seq, SX_ACK, bytes([cmd & 0x7F, flags & 0x7F])))


def _nack(seq, cmd, code, message=""):
    _send_sysex(sx_encode(seq, SX_NACK, bytes([cmd & 0x7F, code & 0x7F]) + _str(message, 48)))


# ---------------------------------------------------------------------------------- telemetry
def _safe(fn, default):
    try:
        return fn()
    except Exception:
        return default


def _tempo():
    if mixer is None or not hasattr(mixer, "getCurrentTempo"):
        return 0.0
    v = _safe(lambda: float(mixer.getCurrentTempo()), 0.0)
    return v / 1000.0 if v > 1000 else v


def _meter():
    if general is not None and hasattr(general, "getRecPPB") and hasattr(general, "getRecPPQ"):
        ppq = _safe(general.getRecPPQ, 0)
        ppb = _safe(general.getRecPPB, 0)
        if ppq:
            return max(1, min(32, int(round(ppb / ppq)))), 4
    return 4, 4


def _flag(mod, name):
    return bool(mod is not None and hasattr(mod, name) and _safe(getattr(mod, name), False))


def collect_state():
    track = max(0, min(125, _state["track"]))
    peak_l = peak_r = 0.0
    if mixer is not None and hasattr(mixer, "getTrackPeaks"):
        peak_l = _safe(lambda: float(mixer.getTrackPeaks(track, getattr(midi, "PEAK_L", 0) if midi is not None else 0)), 0.0)
        peak_r = _safe(lambda: float(mixer.getTrackPeaks(track, getattr(midi, "PEAK_R", 1) if midi is not None else 1)), 0.0)
    num, den = _meter()
    song_mode = transport is not None and hasattr(transport, "getLoopMode") and _safe(transport.getLoopMode, 0) == 1
    song_pos = _safe(transport.getSongPos, 0.0) if transport is not None and hasattr(transport, "getSongPos") else 0.0
    pattern = _safe(patterns.patternNumber, 1) if patterns is not None and hasattr(patterns, "patternNumber") else 1
    return {
        "playing": _flag(transport, "isPlaying"),
        "recording": _flag(transport, "isRecording"),
        "metronome": _flag(ui, "isMetronomeEnabled"),
        "count_in": _flag(ui, "isPrecountEnabled"),
        "song_mode": bool(song_mode),
        "overdub": False,
        "loop_record": _flag(ui, "isLoopRecEnabled"),
        "track": track,
        "channel": max(0, min(127, _state["channel"])),
        "pattern": max(0, int(pattern or 0)),
        "tempo": _tempo(),
        "meter_num": num,
        "meter_den": den,
        "peak_l": max(0.0, peak_l),
        "peak_r": max(0.0, peak_r),
        "song_pos": max(0.0, min(1.0, float(song_pos or 0.0))),
    }


_STATE_FLAGS = ("playing", "recording", "metronome", "count_in", "song_mode", "overdub", "loop_record")


def encode_state(s):
    flags = 0
    for i, key in enumerate(_STATE_FLAGS):
        if s.get(key):
            flags |= 1 << i
    tempo_milli = max(0, min(0xFFFFFF, int(round(float(s.get("tempo", 0.0)) * 1000))))
    return (
        bytes([flags, int(s.get("track", 0)) & 0x7F, int(s.get("channel", 0)) & 0x7F])
        + _u16(int(s.get("pattern", 1)))
        + bytes([tempo_milli & 0xFF, (tempo_milli >> 8) & 0xFF, (tempo_milli >> 16) & 0xFF])
        + bytes([int(s.get("meter_num", 4)) & 0xFF, int(s.get("meter_den", 4)) & 0xFF])
        + _u16(int(round(float(s.get("peak_l", 0.0)) * 10000)))
        + _u16(int(round(float(s.get("peak_r", 0.0)) * 10000)))
        + _u16(max(0, min(10000, int(round(float(s.get("song_pos", 0.0)) * 10000)))))
        + bytes([SCRIPT_VERSION])
    )


def _emit_state_v2(force=False, seq=0):
    payload = encode_state(collect_state())
    now = _now()
    last = _telemetry["last_payload"]
    if not force:
        if now - _telemetry["last_time"] < TELEMETRY_MIN_INTERVAL:
            return False
        if payload == last and now - _telemetry["last_time"] < TELEMETRY_KEEPALIVE:
            return False
    _telemetry["last_payload"] = payload
    _telemetry["last_time"] = now
    return _send_sysex(sx_encode(seq, SX_STATE, payload))


def _emit_state_sysex():
    """Legacy (v1) compact status frame kept for older hosts: F0 7D 'F' 'L' play rec track pat peak F7."""
    if device is None or not hasattr(device, "midiOutSysex"):
        return
    try:
        playing = 1 if (transport and transport.isPlaying()) else 0
        recording = 1 if (transport and transport.isRecording()) else 0
        track = max(0, min(125, _state["track"]))
        pat = patterns.patternNumber() if (patterns and hasattr(patterns, "patternNumber")) else 1
        pat = max(1, min(127, int(pat)))
        peak_raw = 0
        if mixer and hasattr(mixer, "getTrackPeaks"):
            peak_mode = getattr(midi, "PEAK_LR", 2) if midi is not None else 2
            peak_raw = max(0, min(127, int(round(float(mixer.getTrackPeaks(track, peak_mode)) * 100))))
        payload = bytes([0xF0, 0x7D, 0x46, 0x4C, playing, recording, track, pat, peak_raw, 0xF7])
        device.midiOutSysex(payload)
    except Exception:
        pass


def OnInit():
    """Called by FL Studio when the controller script initializes."""
    _set_hint("Connected and ready (SysEx v2).")
    _emit_state_sysex()
    _emit_state_v2(force=True)


def OnDeInit():
    """Called by FL Studio when the controller script unloads."""
    _set_hint("Disconnected.")


def OnIdle():
    """Rate-limited telemetry: at most 10 Hz, only on change, plus a 2 s keep-alive."""
    _emit_state_v2()


# ---------------------------------------------------------------------------------- CC v1 handlers
def _handle_transport(cc, val):
    if transport is None:
        return False
    if cc == CC_PLAY:
        if val < 64:
            _set_hint("Play ignored (value < 64); send Stop to stop")
            return True
        if not transport.isPlaying():
            transport.start()
        _set_hint("Playing")
        return True
    if cc == CC_STOP:
        transport.stop()
        _set_hint("Stopped")
        return True
    if cc == CC_RECORD:
        want_on = val >= 64
        if transport.isRecording() != want_on:
            transport.record()
        _set_hint("Recording ON" if want_on else "Recording OFF")
        return True
    if cc == CC_LOOP_MODE:
        transport.setLoopMode()
        _set_hint("Toggled Pattern/Song mode")
        return True
    if cc == CC_METRONOME:
        transport.globalTransport(_fpt("FPT_Metronome", 110), 1)
        _set_hint("Toggled Metronome")
        return True
    if cc == CC_COUNT_IN:
        transport.globalTransport(_fpt("FPT_CountDown", 115), 1)
        _set_hint("Toggled Count-in")
        return True
    if cc == CC_OVERDUB:
        transport.globalTransport(_fpt("FPT_Overdub", 112), 1)
        _set_hint("Toggled Overdub")
        return True
    if cc == CC_LOOP_RECORD:
        transport.globalTransport(_fpt("FPT_LoopRecord", 113), 1)
        _set_hint("Toggled Loop Record")
        return True
    if cc == CC_UNDO:
        if general is not None and hasattr(general, "undo"):
            general.undo()
            _set_hint("Undo")
            return True
    if cc == CC_SAVE:
        if val < 64:
            return True
        transport.globalTransport(_fpt("FPT_Save", 105), 1)
        _set_hint("Project save requested")
        return True
    if cc == CC_SONG_POS:
        if hasattr(transport, "setSongPos"):
            transport.setSongPos(round(val / 127.0, 4))
            _set_hint(f"Song position {int(round(val / 127.0 * 100))}%")
            return True
    if cc == CC_PATTERN_JUMP:
        if patterns is not None and hasattr(patterns, "jumpToPattern"):
            pat = max(1, int(val))
            patterns.jumpToPattern(pat)
            _set_hint(f"Pattern {pat}")
            return True
    return False


def _handle_mixer(cc, val):
    if mixer is None:
        return False
    track = _state["track"]
    if cc == CC_MIXER_SELECT_TRACK:
        max_tracks = mixer.trackCount() - 1 if hasattr(mixer, "trackCount") else 125
        _state["track"] = max(0, min(val, max_tracks))
        mixer.setTrackNumber(_state["track"])
        _set_hint(f"Target Track {_state['track']}")
        return True
    if cc == CC_MIXER_ARM:
        want_arm = val >= 64
        if hasattr(mixer, "isTrackArmed") and mixer.isTrackArmed(track) != want_arm:
            mixer.armTrack(track)
        elif not hasattr(mixer, "isTrackArmed"):
            mixer.armTrack(track)
        _set_hint(f"Track {track} {'Armed' if want_arm else 'Disarmed'}")
        return True
    if cc == CC_MIXER_MUTE:
        want_mute = val >= 64
        if hasattr(mixer, "isTrackMuted") and mixer.isTrackMuted(track) != want_mute:
            mixer.muteTrack(track)
        elif not hasattr(mixer, "isTrackMuted"):
            mixer.muteTrack(track)
        _set_hint(f"Track {track} {'Muted' if want_mute else 'Unmuted'}")
        return True
    if cc == CC_MIXER_SOLO:
        want_solo = val >= 64
        if hasattr(mixer, "isTrackSolo") and mixer.isTrackSolo(track) != want_solo:
            mixer.soloTrack(track)
        elif not hasattr(mixer, "isTrackSolo"):
            mixer.soloTrack(track)
        _set_hint(f"Track {track} {'Solo' if want_solo else 'Unsolo'}")
        return True
    if cc == CC_MIXER_VOLUME:
        mixer.setTrackVolume(track, round(val / 127.0, 4))
        _set_hint(f"Track {track} Volume {int(round(val / 127.0 * 100))}%")
        return True
    if cc == CC_MIXER_PAN:
        pan = max(-1.0, min(1.0, round((val - 64) / 63.0, 4)))
        mixer.setTrackPan(track, pan)
        _set_hint(f"Track {track} Pan {pan:+.2f}")
        return True
    if cc == CC_MIXER_ROUTE_DEST:
        _state["route_dest"] = max(0, min(val, 125))
        return True
    if cc == CC_MIXER_ROUTE_TOGGLE:
        if hasattr(mixer, "setRouteTo"):
            dest = _state["route_dest"]
            enable = 1 if val >= 64 else 0
            mixer.setRouteTo(track, dest, enable, True)
            _set_hint(f"Route T{track} -> T{dest} {'ON' if enable else 'OFF'}")
            return True
    return False


def _handle_channel_rack(cc, val):
    if channels is None:
        return False
    ch = _state["channel"]
    if cc == CC_CHANNEL_SELECT:
        max_ch = channels.channelCount() - 1 if hasattr(channels, "channelCount") else 127
        _state["channel"] = max(0, min(val, max_ch))
        if hasattr(channels, "selectOneChannel"):
            channels.selectOneChannel(_state["channel"])
        _set_hint(f"Channel {_state['channel']}")
        return True
    if cc == CC_CHANNEL_MUTE:
        channels.muteChannel(ch, 1 if val >= 64 else 0)
        _set_hint(f"Channel {ch} {'Muted' if val >= 64 else 'Unmuted'}")
        return True
    if cc == CC_CHANNEL_SOLO:
        channels.soloChannel(ch, 1 if val >= 64 else 0)
        _set_hint(f"Channel {ch} {'Solo' if val >= 64 else 'Unsolo'}")
        return True
    if cc == CC_CHANNEL_VOLUME:
        channels.setChannelVolume(ch, round(val / 127.0, 4))
        _set_hint(f"Channel {ch} Volume {int(round(val / 127.0 * 100))}%")
        return True
    if cc == CC_CHANNEL_PAN:
        pan = max(-1.0, min(1.0, round((val - 64) / 63.0, 4)))
        if hasattr(channels, "setChannelPan"):
            channels.setChannelPan(ch, pan)
        _set_hint(f"Channel {ch} Pan {pan:+.2f}")
        return True
    return False


def _handle_plugin(cc, val):
    if plugins is None:
        return False
    if cc == CC_PLUGIN_SLOT:
        # 0..9 = Mixer FX slot; 127 = Channel Rack generator plugin
        _state["slot"] = 127 if val == 127 else max(0, min(val, 9))
        return True
    if cc == CC_PLUGIN_PARAM_IDX:
        _state["param_idx"] = max(0, min(val, 127))
        return True
    if cc == CC_PLUGIN_PARAM_VAL:
        slot = _state["slot"]
        param_idx = _state["param_idx"]
        norm = round(val / 127.0, 4)
        if slot == 127:
            ch = _state["channel"]
            if hasattr(plugins, "isValid") and not plugins.isValid(ch, -1):
                _set_hint(f"No plugin on Channel {ch}")
                return True
            plugins.setParamValue(norm, param_idx, ch, -1)
            _set_hint(f"Ch{ch} Param {param_idx} -> {int(round(norm * 100))}%")
            return True
        track = _state["track"]
        if hasattr(plugins, "isValid") and not plugins.isValid(track, slot):
            _set_hint(f"No plugin in Track {track} Slot {slot}")
            return True
        plugins.setParamValue(norm, param_idx, track, slot)
        _set_hint(f"T{track} S{slot} P{param_idx} -> {int(round(norm * 100))}%")
        return True
    return False


def _dispatch_cc(cc, val):
    if cc in (CC_PING, CC_QUERY_STATE):
        _set_hint("Ping received - AI bridge active.")
        _emit_state_sysex()
        _emit_state_v2(force=True)
        return True
    return bool(_handle_transport(cc, val) or _handle_mixer(cc, val) or _handle_channel_rack(cc, val) or _handle_plugin(cc, val))


def OnMidiMsg(event):
    """CC v1 control on channel 16; every other channel passes through to FL (notes reach the selected channel)."""
    status = event.status & 0xF0
    channel = event.status & 0x0F
    if status != MIDI_STATUS_CC or channel != CONTROL_CHANNEL:
        event.handled = False
        return

    if _dispatch_cc(event.data1, event.data2):
        event.handled = True


# ---------------------------------------------------------------------------------- SysEx v2 handlers
def _plugin_slot(target, index, slot):
    """Map protocol (target, index, slot) to FL plugins.* (index, slotIndex)."""
    if target == 1 or slot == SLOT_GENERATOR:
        return index, -1
    return index, slot


def _sx_cc_batch(seq, payload):
    if len(payload) < 2 or len(payload) % 2:
        return _nack(seq, SX_CC_BATCH, ERR_BAD_PAYLOAD, "pairs expected")
    for i in range(0, len(payload), 2):
        cc, val = payload[i], payload[i + 1]
        if not _dispatch_cc(cc, val):
            return _nack(seq, SX_CC_BATCH, ERR_UNHANDLED_CC, f"cc {cc}")
    _ack(seq, SX_CC_BATCH)
    _emit_state_v2(force=True)


def _sx_set_param(seq, payload):
    if plugins is None or len(payload) < 7:
        return _nack(seq, SX_SET_PARAM, ERR_BAD_PAYLOAD if plugins else ERR_API_UNAVAILABLE)
    target, index, slot = payload[0], payload[1], payload[2]
    param, value = _ru16(payload, 3), _ru16(payload, 5) / 65535.0
    idx, sl = _plugin_slot(target, index, slot)
    if hasattr(plugins, "isValid") and not plugins.isValid(idx, sl):
        return _nack(seq, SX_SET_PARAM, ERR_NO_PLUGIN, f"no plugin {idx}/{sl}")
    plugins.setParamValue(value, param, idx, sl)
    _ack(seq, SX_SET_PARAM)


def _sx_plugin_dump(seq, payload):
    if plugins is None or not hasattr(plugins, "getParamCount") or not hasattr(plugins, "getParamName"):
        return _nack(seq, SX_PLUGIN_DUMP_REQ, ERR_API_UNAVAILABLE, "getParamCount/getParamName")
    if len(payload) < 6:
        return _nack(seq, SX_PLUGIN_DUMP_REQ, ERR_BAD_PAYLOAD)
    target, index, slot = payload[0], payload[1], payload[2]
    start, count = _ru16(payload, 3), max(1, min(16, payload[5]))
    idx, sl = _plugin_slot(target, index, slot)
    if hasattr(plugins, "isValid") and not plugins.isValid(idx, sl):
        return _nack(seq, SX_PLUGIN_DUMP_REQ, ERR_NO_PLUGIN, f"no plugin {idx}/{sl}")
    name = plugins.getPluginName(idx, sl) if hasattr(plugins, "getPluginName") else ""
    total = int(plugins.getParamCount(idx, sl))
    items = b""
    n = 0
    for p in range(start, min(total, start + count)):
        items += _u16(p) + _str(plugins.getParamName(p, idx, sl), 32)
        n += 1
    body = bytes([target, index, slot]) + _u16(total) + _u16(start) + _str(name, 48) + bytes([n]) + items
    _send_sysex(sx_encode(seq, SX_PLUGIN_DUMP, body))


def _sx_param_probe(seq, payload):
    if plugins is None or not hasattr(plugins, "getParamValueString") or not hasattr(plugins, "getParamValue"):
        return _nack(seq, SX_PARAM_PROBE, ERR_API_UNAVAILABLE, "getParamValueString")
    if len(payload) < 7:
        return _nack(seq, SX_PARAM_PROBE, ERR_BAD_PAYLOAD)
    target, index, slot = payload[0], payload[1], payload[2]
    param, raw = _ru16(payload, 3), _ru16(payload, 5)
    idx, sl = _plugin_slot(target, index, slot)
    if hasattr(plugins, "isValid") and not plugins.isValid(idx, sl):
        return _nack(seq, SX_PARAM_PROBE, ERR_NO_PLUGIN, f"no plugin {idx}/{sl}")
    old = plugins.getParamValue(param, idx, sl)
    try:
        plugins.setParamValue(raw / 65535.0, param, idx, sl)
        text = plugins.getParamValueString(param, idx, sl)
    finally:
        plugins.setParamValue(old, param, idx, sl)  # probing never leaves the parameter changed
    _send_sysex(sx_encode(seq, SX_PARAM_DISPLAY, _u16(param) + _u16(raw) + _str(text, 32)))


def _sx_grid_set(seq, payload):
    if channels is None or not hasattr(channels, "setGridBit"):
        return _nack(seq, SX_GRID_SET, ERR_API_UNAVAILABLE, "setGridBit")
    if len(payload) < 5:
        return _nack(seq, SX_GRID_SET, ERR_BAD_PAYLOAD)
    ch, pat, steps = payload[0], _ru16(payload, 1), payload[3]
    nmask = (steps + 7) // 8
    if steps < 1 or len(payload) < 5 + nmask:
        return _nack(seq, SX_GRID_SET, ERR_BAD_PAYLOAD)
    mask = payload[4 : 4 + nmask]
    has_vel = payload[4 + nmask]
    vel = payload[5 + nmask : 5 + nmask + steps] if has_vel else b""
    if pat and patterns is not None and hasattr(patterns, "jumpToPattern"):
        if not hasattr(patterns, "patternNumber") or patterns.patternNumber() != pat:
            patterns.jumpToPattern(pat)
    for i in range(steps):
        channels.setGridBit(ch, i, 1 if mask[i // 8] & (1 << (i % 8)) else 0)
    flags = 0
    if has_vel:
        if hasattr(channels, "setStepParameterByIndex") and len(vel) == steps:
            pnum = patterns.patternNumber() if (patterns is not None and hasattr(patterns, "patternNumber")) else 1
            pvel = getattr(midi, "pVelocity", 1) if midi is not None else 1
            try:
                for i in range(steps):
                    if mask[i // 8] & (1 << (i % 8)):
                        channels.setStepParameterByIndex(ch, pnum, i, pvel, vel[i])
            except Exception:
                flags |= 1  # velocities skipped (API signature differs on this FL version)
        else:
            flags |= 1
    _ack(seq, SX_GRID_SET, flags)


def _sx_mixer_nudge(seq, payload):
    if mixer is None or not (hasattr(mixer, "getTrackVolume") and hasattr(mixer, "setTrackVolume")) or len(payload) < 3:
        return _nack(seq, SX_MIXER_NUDGE_DB, ERR_API_UNAVAILABLE, "getTrackVolume/setTrackVolume")
    track = payload[0]
    raw = _ru16(payload, 1)
    delta = (raw - 0x10000 if raw & 0x8000 else raw) / 100.0
    try:
        cur_norm = float(mixer.getTrackVolume(track))
        cur_db = float(mixer.getTrackVolume(track, 1))  # mode 1 = dB (verify on your FL version)
    except Exception:
        return _nack(seq, SX_MIXER_NUDGE_DB, ERR_API_UNAVAILABLE, "getTrackVolume dB mode")
    target_db = cur_db + max(-1.0, min(1.0, delta))  # hard cap: never more than 1 dB per command
    lo, hi = 0.0, 1.0
    for _ in range(16):  # fader law is not linear in dB: binary-search the normalised fader value
        mid = (lo + hi) / 2
        mixer.setTrackVolume(track, mid)
        if float(mixer.getTrackVolume(track, 1)) < target_db:
            lo = mid
        else:
            hi = mid
    final = (lo + hi) / 2
    if not (0.0 <= final <= 1.0):
        mixer.setTrackVolume(track, cur_norm)
        return _nack(seq, SX_MIXER_NUDGE_DB, ERR_EXCEPTION, "search failed")
    mixer.setTrackVolume(track, final)
    _ack(seq, SX_MIXER_NUDGE_DB)


_SX_HANDLERS = {
    SX_CC_BATCH: _sx_cc_batch,
    SX_SET_PARAM: _sx_set_param,
    SX_PLUGIN_DUMP_REQ: _sx_plugin_dump,
    SX_PARAM_PROBE: _sx_param_probe,
    SX_GRID_SET: _sx_grid_set,
    SX_MIXER_NUDGE_DB: _sx_mixer_nudge,
}


def OnSysEx(event):
    """SysEx v2 commands from the host. Unknown/foreign SysEx is left unhandled."""
    raw = getattr(event, "sysex", None)
    decoded = sx_decode(raw) if raw else None
    if decoded is None:
        return
    seq, cmd, payload = decoded
    event.handled = True
    if cmd == SX_PING:
        _ack(seq, SX_PING, SCRIPT_VERSION)
        _emit_state_v2(force=True, seq=seq)
        return
    handler = _SX_HANDLERS.get(cmd)
    if handler is None:
        _nack(seq, cmd, ERR_UNKNOWN_CMD, "unknown command")
        return
    try:
        handler(seq, payload)
    except Exception as exc:  # never let a bad frame kill the script
        _nack(seq, cmd, ERR_EXCEPTION, str(exc)[:48])
