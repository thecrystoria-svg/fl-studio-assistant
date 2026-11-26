"""System, driver, MIDI bridge, and FL Studio readiness diagnostics."""

from __future__ import annotations

from typing import Any

from .win_audio_midi import (
    detect_fl_studio,
    list_asio_drivers,
    list_audio_devices,
    list_midi_ports,
)

CMD_PORT_KEYWORDS = ("fla-cmd", "fla cmd", "fla_cmd", "flacmd")
STATE_PORT_KEYWORDS = ("fla-state", "fla state", "fla_state", "flastate")
LEGACY_PORT_KEYWORDS = ("flassistant", "fl assistant", "loopmidi")
PREFERRED_VIRTUAL_PORT_KEYWORDS = CMD_PORT_KEYWORDS + LEGACY_PORT_KEYWORDS

TWO_PORT_HELP = (
    "In loopMIDI create TWO ports named exactly `FLA-Cmd` (assistant -> FL) and `FLA-State` (FL -> assistant). "
    "In FL Studio F10 -> MIDI: enable `FLA-Cmd` under Input with Controller type `FL Studio AI Assistant`, select "
    "`FLA-State` under Output, and give both the SAME Port number."
)


def _pick(ports: list[dict[str, Any]], keywords: tuple[str, ...]) -> dict[str, Any] | None:
    for kw in keywords:
        for p in ports:
            if kw in str(p.get("name", "")).lower():
                return p
    return None


def find_virtual_midi_ports(midi_ports: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Identify the best matching virtual MIDI output/input port for FL Studio control (v1 compatible)."""
    outputs = midi_ports.get("outputs", [])
    inputs = midi_ports.get("inputs", [])
    out_port = _pick(outputs, PREFERRED_VIRTUAL_PORT_KEYWORDS)
    in_port = _pick(inputs, STATE_PORT_KEYWORDS) or _pick(inputs, LEGACY_PORT_KEYWORDS)
    return {"out_port": out_port, "in_port": in_port, "has_virtual_bridge": out_port is not None}


def find_fla_ports(midi_ports: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Resolve the two-port SysEx v2 setup: FLA-Cmd output (to FL) + FLA-State input (from FL)."""
    outputs = midi_ports.get("outputs", [])
    inputs = midi_ports.get("inputs", [])
    cmd = _pick(outputs, CMD_PORT_KEYWORDS)
    state = _pick(inputs, STATE_PORT_KEYWORDS)
    legacy = _pick(outputs, LEGACY_PORT_KEYWORDS)
    if cmd and state:
        mode, msg = "v2_two_port", "Two-way SysEx v2 ready: FLA-Cmd -> FL, FLA-State -> assistant."
    elif cmd:
        mode, msg = "one_way", "Only `FLA-Cmd` found: commands work, but live FL state/ACKs need a second port `FLA-State`. " + TWO_PORT_HELP
    elif state:
        mode, msg = "state_only", "Only `FLA-State` found: the assistant can listen but cannot send. Create `FLA-Cmd` too. " + TWO_PORT_HELP
    elif legacy:
        mode, msg = "v1_single_port", f"Legacy single port `{legacy['name']}`: one-way CC v1 control only. " + TWO_PORT_HELP
    else:
        mode, msg = "missing", "No virtual MIDI ports found. " + TWO_PORT_HELP
    return {"mode": mode, "cmd_out": cmd or legacy, "state_in": state, "message": msg}


def run_doctor() -> dict[str, Any]:
    """Inspect FL Studio, ASIO drivers, audio devices, and virtual MIDI readiness."""
    fl_info = detect_fl_studio()
    asio_drivers = list_asio_drivers()
    audio_devices = list_audio_devices()
    midi_ports = list_midi_ports()
    virtual_midi = find_virtual_midi_ports(midi_ports)
    fla_ports = find_fla_ports(midi_ports)

    issues: list[dict[str, str]] = []
    fix_steps: list[str] = []

    if not fl_info["installed"]:
        issues.append(
            {
                "code": "FL_NOT_FOUND",
                "severity": "blocker",
                "message": "FL Studio installation or user data folder was not found on this PC.",
            }
        )
        fix_steps.append("Install FL Studio (and open it once so Documents\\Image-Line\\FL Studio is created).")

    if not asio_drivers:
        issues.append(
            {
                "code": "NO_ASIO_DRIVER",
                "severity": "warning",
                "message": "No ASIO drivers registered in Windows. Low-latency recording needs FL Studio ASIO or your interface's ASIO driver.",
            }
        )
        fix_steps.append("Install FL Studio (includes FL Studio ASIO) or your audio interface's official ASIO driver.")

    if not audio_devices["inputs"]:
        issues.append(
            {
                "code": "NO_AUDIO_INPUT",
                "severity": "warning",
                "message": "No microphone or audio input device found in Windows.",
            }
        )
        fix_steps.append("Connect your microphone or audio interface and enable it in Windows Sound Settings.")

    if not virtual_midi["has_virtual_bridge"]:
        issues.append(
            {
                "code": "NO_VIRTUAL_MIDI",
                "severity": "blocker",
                "message": "No loopMIDI / FLAssistant virtual MIDI port detected. The AI cannot send commands to FL Studio without it.",
            }
        )
        fix_steps.append("Install loopMIDI (`winget install TobiasErichsen.loopMIDI`). " + TWO_PORT_HELP)
    elif fla_ports["mode"] != "v2_two_port":
        issues.append({"code": "FLA_TWO_PORT_INCOMPLETE", "severity": "warning", "message": fla_ports["message"]})
        fix_steps.append(fla_ports["message"])

    if fl_info["installed"] and not fl_info["script_installed"]:
        issues.append(
            {
                "code": "FL_SCRIPT_NOT_INSTALLED",
                "severity": "blocker",
                "message": "FLAssistant MIDI controller script is not yet copied into FL Studio's Hardware folder.",
            }
        )
        fix_steps.append(
            "Click `Install FL Script` in the dashboard (or run `python -m fl_assistant.installer`), then in FL Studio F10 select controller `FL Studio AI Assistant` on input FLA-Cmd."
        )

    blockers = [i for i in issues if i["severity"] == "blocker"]
    return {
        "ok": True,
        "ready_for_full_control": len(blockers) == 0,
        "fl_studio": fl_info,
        "asio_drivers": asio_drivers,
        "audio_devices": audio_devices,
        "midi_ports": midi_ports,
        "virtual_midi": virtual_midi,
        "fla_ports": fla_ports,
        "issues": issues,
        "fix_steps": fix_steps,
    }


def studio_brief() -> dict[str, Any]:
    """Return a minimal, low-token studio readiness snapshot for AI agents."""
    doc = run_doctor()
    return {
        "ok": True,
        "ready": doc["ready_for_full_control"],
        "fl_installed": doc["fl_studio"]["installed"],
        "fl_script": doc["fl_studio"]["script_installed"],
        "midi_bridge": doc["virtual_midi"]["out_port"]["name"] if doc["virtual_midi"]["out_port"] else None,
        "midi_mode": doc["fla_ports"]["mode"],
        "asio": doc["asio_drivers"],
        "inputs": [d["name"] for d in doc["audio_devices"]["inputs"]],
        "next_fix": doc["fix_steps"][0] if doc["fix_steps"] else "Ready to record and mix.",
    }

