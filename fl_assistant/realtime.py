"""Zero-token realtime natural-language FL Studio command router, proactive coach, and optional voice STT.

Safety design (Phase 0):
* Commands are matched with an anchored grammar (``re.fullmatch`` after stripping polite prefixes and
  harmless suffixes), never by substring search, so "make track 4 warmer" never arms a track and
  "how do I record vocals" never starts recording.
* Questions ("how / what / should I ...", or a "?") and negated sentences ("don't record yet") never
  trigger MIDI; they fall through to the local knowledge base or AI escalation.
* ``record``, ``undo`` and ``save`` change the project, so they are staged and only executed after an explicit
  "confirm" / "yes" within ``CONFIRM_TTL_SEC``. Any other utterance cancels the pending action.
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any, Callable

from .acoustics import bpm_timing_grid
from .bridge import FLBridge
from .doctor import studio_brief
from .escalation import build_escalation_packet
from .knowledge import search_knowledge
from .win_audio_midi import test_microphone_signal

CONFIRM_TTL_SEC = 20.0
BRIEF_CACHE_SEC = 10.0

_T = r"(?:mixer\s+|insert\s+)?(?:track|insert|mixer)\s*(\d{1,3})"
_PCT = r"(\d{1,3}(?:\.\d+)?)\s*(?:%|percent)?"

_PREFIX = re.compile(
    r"^(?:(?:hey|ok|okay)\s+studio\b[\s,]*)?(?:(?:please|kindly|can you|could you|would you|will you)\s+)*"
)
_SUFFIX = re.compile(r"(?:\s+(?:please|now|right now|for me|thanks|thank you))+$")
_NEGATION = re.compile(r"\b(?:don'?t|do not|never|not now|not yet|no need to|without|instead of|shouldn'?t|wouldn'?t)\b")
_QUESTION_START = re.compile(
    r"^(?:how|what|why|where|when|which|who|whose|should|shall|is|are|am|was|were|does|do|did|"
    r"can i|could i|would i|may i|might|explain|tell me|teach me|help me understand)\b"
)
_ACTION_WORDS = re.compile(r"\b(?:record\w*|rec|play\w*|stop\w*|pause|start\w*|undo|mute|unmute|solo|unsolo|arm|disarm|pattern|metronome|count[\s-]?in|save|volume|level)\b")

_CONFIRM = re.compile(r"(?:yes|yeah|yep|yup|confirm(?:ed)?|do it|go ahead|yes do it|ok do it|confirm (?:record(?:ing)?|undo|save))")
_CANCEL = re.compile(r"(?:no|nope|cancel|never ?mind|abort|stop|don'?t)")

_STATUS = re.compile(
    r"(?:check\s+(?:the\s+)?(?:setup|drivers?|connection|status)|(?:run\s+)?doctor|status|studio\s+status|"
    r"is\s+fl(?:\s+studio)?\s+ready)"
)
_MIC = re.compile(
    r"(?:check|test)\s+(?:the\s+|my\s+)?(?:mic|microphone|input)(?:\s+level)?(?:\s+device\s*(\d{1,2}))?|"
    r"mic(?:rophone)?\s+level"
)
_STATE_Q = re.compile(r"(?:what(?:'s| is)\s+)?(?:the\s+)?(?:current\s+|project\s+)?(?:tempo|bpm|fl\s+state|studio\s+state)(?:\s+now)?")
_BPM = re.compile(r"\b(?:bpm|tempo)\s*(?:is|=|to|at|of)?\s*(\d{2,3}(?:\.\d+)?)\b|\b(\d{2,3}(?:\.\d+)?)\s*bpm\b")

# Anchored action grammar: (intent, compiled pattern)
_GRAMMAR: list[tuple[str, re.Pattern[str]]] = [
    ("save", re.compile(r"save(?:\s+(?:the\s+|my\s+)?(?:project|song|session|file|it))?")),
    ("record_off", re.compile(r"(?:(?:stop|end)\s+record(?:ing)?|record(?:ing)?\s+off|turn\s+off\s+record(?:ing)?|cut)")),
    ("replay", re.compile(r"(?:replay|play\s+(?:it|that)\s+back|play\s+from\s+the\s+(?:start|top|beginning)|from\s+the\s+top)")),
    ("stop", re.compile(r"(?:stop|pause)(?:\s+(?:playback|playing|the\s+song|the\s+beat|it|music|the\s+music))?")),
    (
        "record",
        re.compile(
            rf"(?:arm\s+{_T}\s+and\s+)?(?:start\s+recording|start\s+record|record(?:ing)?|rec)(?:\s+(?:on\s+)?{_T})?"
        ),
    ),
    ("play", re.compile(r"(?:play|resume|start\s+playback|start\s+playing)(?:\s+(?:the\s+song|the\s+beat|it|music|the\s+music|playback))?")),
    ("disarm", re.compile(rf"(?:disarm|unarm)\s+{_T}")),
    ("arm", re.compile(rf"arm\s+{_T}")),
    ("mixer_toggle", re.compile(rf"(un)?(mute|solo)\s+{_T}")),
    ("mixer_toggle_rev", re.compile(rf"{_T}\s+(un)?(mute|solo)")),
    (
        "volume",
        re.compile(rf"(?:set\s+)?{_T}\s+(?:volume|vol|level|fader)\s+(?:to\s+|at\s+)?{_PCT}"),
    ),
    (
        "volume_rev",
        re.compile(rf"(?:set\s+)?(?:the\s+)?(?:volume|vol|level|fader)\s+(?:of|on|for)\s+{_T}\s+(?:to\s+|at\s+)?{_PCT}"),
    ),
    ("undo", re.compile(r"undo(?:\s+(?:that|it|the\s+last\s+(?:action|change|step)|last\s+(?:action|change|step)))?")),
    ("metronome", re.compile(r"(?:toggle\s+)?(?:the\s+)?metronome")),
    ("count_in", re.compile(r"(?:toggle\s+)?(?:the\s+)?count[\s-]?in")),
    ("pattern", re.compile(r"(?:go\s+to\s+|jump\s+to\s+|switch\s+to\s+|select\s+)?pattern\s+(\d{1,3})")),
]


def normalize_utterance(text: str) -> str:
    """Lower-case, unify apostrophes, drop punctuation (keeps ' % . ?), collapse whitespace."""
    q = text.lower().replace("’", "'").replace("‘", "'")
    q = re.sub(r"[^\w\s'%.?-]", " ", q)
    q = re.sub(r"(?<!\d)\.|\.(?!\d)", " ", q)  # keep decimal points only
    return re.sub(r"\s+", " ", q).strip()


def command_core(q: str) -> str:
    core = _PREFIX.sub("", q).strip()
    core = core.rstrip("?").strip()
    return _SUFFIX.sub("", core).strip()


class RealtimeStudioAssistant:
    """Executes common studio voice/text intents locally in <5 ms with 0 LLM tokens and proactive suggestions."""

    def __init__(
        self,
        bridge: FLBridge | None = None,
        brief_fn: Callable[[], dict[str, Any]] | None = None,
        clock: Callable[[], float] | None = None,
        mic_fn: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.bridge = bridge or FLBridge()
        self._brief_fn = brief_fn or studio_brief
        self._clock = clock or time.monotonic
        self._mic_fn = mic_fn or test_microphone_signal
        self._brief_cache: tuple[float, dict[str, Any]] | None = None
        self._pending: dict[str, Any] | None = None
        self._lock = threading.RLock()

    # ---------------------------------------------------------------- helpers
    def _brief(self) -> dict[str, Any]:
        now = self._clock()
        if self._brief_cache is None or now - self._brief_cache[0] > BRIEF_CACHE_SEC:
            self._brief_cache = (now, self._brief_fn())
        return self._brief_cache[1]

    def proactive_suggestion(self, context: str = "") -> str:
        """Return one concise next-step coaching tip based on live readiness or last action."""
        brief = self._brief()
        if not brief.get("ready"):
            return brief.get("next_fix", "Run the setup check.")
        if context == "record_on":
            return "Recording armed/started: sing or play at -12 to -6 dBFS peak; say 'stop recording' when done."
        if context == "stop":
            return "Stopped. Say 'undo' (then 'confirm') to discard a bad take, or drop the exported .wav into Analyze."
        if context == "mic_ok":
            return "Mic looks clean. Say 'record track 1' when you're ready to lay a take."
        return "Studio ready. Say 'check mic', 'record track 1', 'bpm 140', or ask any mixing/DJ/plugin question."

    @staticmethod
    def _local(reply: str, intent: str, ok: bool = True, suggestion: str = "", data: Any = None, **extra: Any) -> dict[str, Any]:
        out = {
            "ok": ok,
            "intent": intent,
            "handled_locally": True,
            "tokens_used": 0,
            "escalate_to_ai": False,
            "reply": reply,
            "suggestion": suggestion,
            "data": data,
        }
        out.update(extra)
        return out

    def _midi_reply(self, res: dict[str, Any], success_msg: str, intent: str, ctx: str = "") -> dict[str, Any]:
        if not res.get("ok"):
            return self._local(res.get("message", "Command failed."), intent, ok=False, suggestion=self.proactive_suggestion(), data=res)
        return self._local(success_msg, intent, suggestion=self.proactive_suggestion(ctx), data=res)

    # ---------------------------------------------------------------- confirmation flow
    def _stage(self, kind: str, prompt: str, **params: Any) -> dict[str, Any]:
        self._pending = {"kind": kind, "params": params, "expires_at": self._clock() + CONFIRM_TTL_SEC}
        return self._local(
            f"{prompt} Say 'confirm' to go ahead or 'cancel'.",
            kind,
            suggestion="This changes your FL Studio project, so I need a clear 'confirm'.",
            data={"pending": kind, **params},
            awaiting_confirmation=True,
            code="CONFIRMATION_REQUIRED",
        )

    def _execute_pending(self, pending: dict[str, Any]) -> dict[str, Any]:
        kind, params = pending["kind"], pending["params"]
        if kind == "record":
            track = params.get("track")
            if track is not None:
                arm_res = self.bridge.mixer_action(track, "arm", True)
                if not arm_res.get("ok"):
                    return self._midi_reply(arm_res, "", "record")
            res = self.bridge.transport_action("record", enabled=True, confirmed=True)
            if res.get("ok"):
                play = self.bridge.transport_action("play", enabled=True)
                if not play.get("ok"):
                    res = play
            msg = f"Track {track} armed and recording started." if track is not None else "Recording started."
            return self._midi_reply(res, msg, "record", "record_on")
        if kind == "undo":
            return self._midi_reply(self.bridge.transport_action("undo", confirmed=True), "Undid last action in FL Studio.", "undo")
        if kind == "save":
            return self._midi_reply(self.bridge.transport_action("save", confirmed=True), "Asked FL Studio to save the project.", "save")
        return self._local("Nothing to confirm.", "confirm", ok=False)

    # ---------------------------------------------------------------- main entry
    def handle_utterance(self, text: str) -> dict[str, Any]:
        """Parse and execute a user command locally (0 LLM tokens) and suggest the next step."""
        with self._lock:  # serialises the confirm/cancel state across WebSocket, HTTP and MCP callers
            return self._handle(text)

    def _handle(self, text: str) -> dict[str, Any]:
        raw = str(text or "").strip()
        if not raw:
            return {"ok": False, "code": "EMPTY_INPUT", "intent": "none", "message": "Provide a spoken or typed command.",
                    "handled_locally": True, "tokens_used": 0, "escalate_to_ai": False, "reply": "Provide a spoken or typed command."}
        q = normalize_utterance(raw)
        core = command_core(q)

        # 0. Pending confirmation (record / undo)
        pending, self._pending = self._pending, None
        if pending is not None:
            if self._clock() > pending["expires_at"]:
                pending = None
            elif _CONFIRM.fullmatch(core):
                return self._execute_pending(pending)
            elif _CANCEL.fullmatch(core):
                return self._local(f"Cancelled {pending['kind']}. Nothing was sent to FL Studio.", "cancel")
        if _CONFIRM.fullmatch(core) or _CANCEL.fullmatch(core) and core != "stop":
            return self._local("There is nothing waiting for confirmation.", "confirm", ok=True)

        negated = bool(_NEGATION.search(q))
        is_question = "?" in q or bool(_QUESTION_START.match(core))

        # 1. Negated sentences never act.
        if negated and _ACTION_WORDS.search(q):
            return self._local("Okay, I won't do that. Nothing was sent to FL Studio.", "negated")

        if not negated:
            # 2. Setup / doctor (informational)
            if _STATUS.fullmatch(core):
                brief = self._brief_fn()
                self._brief_cache = (self._clock(), brief)
                reply = "FL Studio and virtual MIDI bridge are ready." if brief.get("ready") else f"Setup needs attention: {brief.get('next_fix')}"
                return self._local(reply, "status", suggestion=brief.get("next_fix", ""), data=brief)

            # 2b. Live FL state questions (answered from SysEx telemetry, 0 tokens)
            if _STATE_Q.fullmatch(core):
                return self._state_reply()

            # 3. Live mic check
            m = _MIC.fullmatch(core)
            if m:
                dev_id = int(m.group(1)) if m.group(1) else 0
                res = self._mic_fn(device_id=dev_id, duration_sec=1.2)
                if not res.get("ok"):
                    return self._local(res.get("message", "Mic check failed."), "mic_check", ok=False,
                                       suggestion="Check Windows Privacy -> Microphone or plug in your interface.", data=res)
                return self._local(
                    f"Mic status: {res['status']} (Peak {res['peak_dbfs']} dBFS). {res['advice']}",
                    "mic_check",
                    suggestion=self.proactive_suggestion("mic_ok" if res["status"] == "healthy" else ""),
                    data=res,
                )

            # 4. Anchored action grammar (never for questions)
            if not is_question:
                action = self._match_action(core)
                if action is not None:
                    return action

        # 5. BPM / tempo grid (informational; allowed for questions)
        bpm_match = _BPM.search(q)
        if bpm_match:
            bpm_val = float(bpm_match.group(1) or bpm_match.group(2))
            grid = bpm_timing_grid(bpm_val)
            if not grid.get("ok"):
                return self._local(grid["message"], "bpm", ok=False, data=grid)
            tips = grid["fl_studio_tips"]
            return self._local(
                (
                    f"At {bpm_val:g} BPM: Reverb pre-delay {tips['vocal_reverb_predelay_ms']}, "
                    f"Slap delay {tips['slap_delay_ms']}, Comp release {tips['compressor_release_groove_ms']}."
                ),
                "bpm",
                suggestion="Apply that pre-delay in Fruity Reeverb 2 (PREDEL) so vocals stay crisp in front of the beat.",
                data=grid,
            )

        # 6. Local knowledge (0 LLM tokens)
        kb = search_knowledge(q, limit=3, compact=True)
        if kb.get("ok") and kb.get("results"):
            return self._local(
                " | ".join(r["guidance"] for r in kb["results"]),
                "knowledge",
                suggestion="Want me to run a WAV mix/distribution check or control an FL Studio track?",
                data=kb,
            )

        return {
            "ok": True,
            "intent": "escalate",
            "handled_locally": False,
            "tokens_used": 0,
            "escalate_to_ai": True,
            "reply": "No direct local shortcut matched—ask your connected Claude or Antigravity AI via MCP for custom creative advice.",
            "suggestion": self.proactive_suggestion(),
            "data": None,
            "escalation_packet": build_escalation_packet(raw, state=self._live_state()),
        }

    def _live_state(self) -> dict[str, Any]:
        getter = getattr(self.bridge, "get_state", None)
        if getter is None:
            return {}
        try:
            res = getter()
        except Exception:
            return {}
        return res.get("state", {}) if isinstance(res, dict) else {}

    def _state_reply(self) -> dict[str, Any]:
        st = self._live_state()
        if not st or not st.get("connected"):
            return self._local("I can't see FL Studio's live state yet. Set up the FLA-State port (see setup check).", "state", ok=False, data=st or None)
        parts = [f"Tempo {st.get('tempo'):g} BPM" if st.get("tempo") else "Tempo unknown", f"meter {st.get('meter')}",
                 "playing" if st.get("playing") else "stopped", "RECORDING" if st.get("recording") else "not recording",
                 f"track {st.get('track')}", f"pattern {st.get('pattern')}"]
        return self._local(", ".join(parts) + ".", "state", data=st)

    def _match_action(self, core: str) -> dict[str, Any] | None:
        for intent, pattern in _GRAMMAR:
            m = pattern.fullmatch(core)
            if not m:
                continue
            g = m.groups()
            if intent == "save":
                return self._stage("save", "Ready to save your FL Studio project.")
            if intent == "record_off":
                return self._midi_reply(self.bridge.transport_action("record", enabled=False), "Recording turned OFF.", "record_off", "stop")
            if intent == "stop":
                return self._midi_reply(self.bridge.transport_action("stop"), "Playback stopped.", "stop", "stop")
            if intent == "record":
                tracks = [int(x) for x in g if x is not None]
                if len(set(tracks)) > 1:
                    return self._local("Two different tracks were named; say one track to record on.", "record", ok=False)
                track = tracks[0] if tracks else None
                if track is not None and not (0 <= track <= 125):
                    return self._local(f"Track must be 0..125, got {track}.", "record", ok=False)
                where = f" on track {track}" if track is not None else ""
                return self._stage("record", f"Ready to arm and record{where}.", track=track)
            if intent == "replay":
                if hasattr(self.bridge, "replay"):
                    return self._midi_reply(self.bridge.replay(), "Back to the start and playing.", "replay")
                first = self.bridge.transport_action("song_pos", value=0.0)
                if not first.get("ok"):
                    return self._midi_reply(first, "", "replay")
                return self._midi_reply(self.bridge.transport_action("play"), "Back to the start and playing.", "replay")
            if intent == "play":
                return self._midi_reply(self.bridge.transport_action("play"), "Playback started.", "play")
            if intent in {"arm", "disarm"}:
                track = int(g[0])
                on = intent == "arm"
                return self._midi_reply(self.bridge.mixer_action(track, "arm", on), f"{'Armed' if on else 'Disarmed'} Track {track}.", intent)
            if intent in {"mixer_toggle", "mixer_toggle_rev"}:
                if intent == "mixer_toggle":
                    un, what, track_s = g
                else:
                    track_s, un, what = g
                track, on = int(track_s), not un
                verb = ("" if on else "Un") + ("muted" if what == "mute" else "soloed")
                return self._midi_reply(self.bridge.mixer_action(track, what, on), f"{verb.capitalize()} Track {track}.", what)
            if intent in {"volume", "volume_rev"}:
                track, pct = int(g[0]), float(g[1])
                if pct > 100:
                    return self._local("Volume must be 0..100%.", "volume", ok=False)
                return self._midi_reply(
                    self.bridge.mixer_action(track, "volume", pct / 100.0), f"Set Track {track} volume to {pct:g}%.", "volume"
                )
            if intent == "undo":
                return self._stage("undo", "Ready to undo the last action in FL Studio.")
            if intent == "metronome":
                return self._midi_reply(self.bridge.transport_action("metronome"), "Toggled metronome.", "metronome")
            if intent == "count_in":
                return self._midi_reply(self.bridge.transport_action("count_in"), "Toggled recording count-in.", "count_in")
            if intent == "pattern":
                pat = int(g[0])
                return self._midi_reply(self.bridge.transport_action("pattern_jump", value=pat), f"Switched to Pattern {pat}.", "pattern")
        return None
