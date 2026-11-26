"""Deploy device_FLAssistant.py into FL Studio's Settings\\Hardware folder (through SafeIO).

Writing into the FL user-data folder is allowed; FL's program installation stays protected by safety.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .safety import FLWriteBlocked, check_fl_write_allowed, safe_copy, safe_mkdir
from .win_audio_midi import detect_fl_studio

SOURCE_SCRIPT = Path(__file__).resolve().parent / "fl_script" / "device_FLAssistant.py"
NEXT_STEP = (
    "In FL Studio press F10 -> MIDI: Input `FLA-Cmd` -> Enable -> Controller type `FL Studio AI Assistant`; "
    "Output `FLA-State`; give both the same Port number."
)


def install_fl_script(custom_hardware_dir: str | None = None) -> dict[str, Any]:
    """Copy the controller script into <FL user data>\\Settings\\Hardware\\FLAssistant\\ (auto-detected)."""
    if not SOURCE_SCRIPT.exists():
        return {"ok": False, "code": "SOURCE_MISSING", "message": f"Controller script missing at {SOURCE_SCRIPT}"}

    if custom_hardware_dir:
        hardware_dir = Path(custom_hardware_dir)
    else:
        hw = detect_fl_studio().get("hardware_dir")
        if not hw:
            return {
                "ok": False,
                "code": "FL_NOT_FOUND",
                "source_script": str(SOURCE_SCRIPT),
                "message": "FL Studio's Settings\\Hardware folder was not found. Install FL Studio and open it once, then retry.",
            }
        hardware_dir = Path(hw)

    target_file = hardware_dir / "FLAssistant" / "device_FLAssistant.py"
    guard = check_fl_write_allowed(target_file)
    if not guard["ok"]:
        return {"ok": False, "code": guard["code"], "source_script": str(SOURCE_SCRIPT), "message": guard["message"]}
    try:
        safe_mkdir(target_file.parent)
        safe_copy(SOURCE_SCRIPT, target_file)
    except FLWriteBlocked as exc:
        return {"ok": False, "code": "FL_FILES_RESTRICTED", "message": str(exc)}
    except OSError as exc:
        return {"ok": False, "code": "INSTALL_FAILED", "message": str(exc)}
    return {"ok": True, "installed_path": str(target_file), "next_step": NEXT_STEP}


if __name__ == "__main__":
    import json

    print(json.dumps(install_fl_script(), indent=2))
