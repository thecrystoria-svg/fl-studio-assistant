"""Safety boundary: FL program install + binaries protected; FL user content writable. SafeIO, audit hook, AST scan."""

from __future__ import annotations

import ast
import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import fl_assistant  # noqa: F401  (importing the package installs the audit hook)
from fl_assistant import safety
from fl_assistant.safety import (
    FLWriteBlocked,
    check_fl_write_allowed,
    get_safety_policy,
    is_protected_path,
    register_protected_root,
    safe_copy,
    safe_mkdir,
    safe_open_write,
    safe_temp_path,
    safe_write_bytes,
    safe_write_text,
)

PKG_DIR = Path(fl_assistant.__file__).resolve().parent
REPO_DIR = PKG_DIR.parent

# --------------------------------------------------------------------------------------------
# AST write scan: only safety.py may write to the filesystem.
# --------------------------------------------------------------------------------------------
_OS_WRITE_FUNCS = {"remove", "unlink", "rename", "replace", "rmdir", "removedirs", "mkdir", "makedirs", "truncate",
                   "symlink", "link", "renames", "chmod", "utime"}
_TEMPFILE_FUNCS = {"NamedTemporaryFile", "TemporaryFile", "SpooledTemporaryFile", "mkstemp", "mkdtemp", "TemporaryDirectory"}
_WRITE_ATTRS = {"write_text", "write_bytes", "mkdir", "unlink", "touch", "rmdir", "rename", "symlink_to",
                "hardlink_to", "tofile", "savez", "savetxt"}
_NP_SAVERS = {"save", "savez", "savez_compressed", "savetxt"}


def _mode_is_write(node: ast.Call, pos: int) -> bool:
    mode = None
    if len(node.args) > pos:
        mode = node.args[pos]
    for kw in node.keywords:
        if kw.arg == "mode":
            mode = kw.value
    if mode is None:
        return False
    if isinstance(mode, ast.Constant) and isinstance(mode.value, str):
        return any(ch in mode.value for ch in "wax+")
    return True  # dynamic mode -> treat as write (must go through SafeIO)


def scan_source_for_writes(source: str, filename: str = "<src>") -> list[str]:
    """Return human-readable violations of the 'only SafeIO writes' rule."""
    tree = ast.parse(source, filename)
    out: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in {"shutil", "tempfile"}:
            out.append(f"{filename}:{node.lineno} from {node.module} import ...")
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        where = f"{filename}:{node.lineno}"
        if isinstance(f, ast.Name) and f.id == "open" and _mode_is_write(node, 1):
            out.append(f"{where} open(..., write mode)")
        elif isinstance(f, ast.Attribute):
            base = f.value.id if isinstance(f.value, ast.Name) else None
            if base == "os" and f.attr in _OS_WRITE_FUNCS:
                out.append(f"{where} os.{f.attr}")
            elif base == "shutil":
                out.append(f"{where} shutil.{f.attr}")
            elif base == "tempfile" and f.attr in _TEMPFILE_FUNCS:
                out.append(f"{where} tempfile.{f.attr}")
            elif base in {"np", "numpy"} and f.attr in _NP_SAVERS:
                out.append(f"{where} np.{f.attr}")
            elif base in {"io", "codecs", "wave", "aifc", "sunau"} and f.attr == "open" and _mode_is_write(node, 1):
                out.append(f"{where} {base}.open(write mode)")
            elif f.attr == "open" and base not in {"io", "codecs", "wave", "aifc", "sunau", "os"} and _mode_is_write(node, 0):
                out.append(f"{where} <path>.open(write mode)")
            elif f.attr in _WRITE_ATTRS:
                out.append(f"{where} .{f.attr}()")
    return out


def _package_sources() -> list[Path]:
    return sorted(p for p in PKG_DIR.rglob("*.py") if "__pycache__" not in p.parts)


def test_ast_scan_only_safety_module_writes():
    violations: list[str] = []
    for path in _package_sources():
        if path.name == "safety.py" and path.parent == PKG_DIR:
            continue
        violations += scan_source_for_writes(path.read_text(encoding="utf-8"), str(path.relative_to(REPO_DIR)))
    assert violations == [], "Direct filesystem writes outside fl_assistant/safety.py:\n" + "\n".join(violations)


def test_ast_scanner_detects_planted_violations():
    planted = textwrap.dedent(
        """
        import os, shutil, tempfile
        from pathlib import Path
        from shutil import copy2
        open("a.flp", "wb")
        open(p, mode="a")
        Path("x").write_text("y")
        Path("x").open("w")
        os.rename("a", "b")
        shutil.copy2("a", "b")
        tempfile.NamedTemporaryFile()
        np.save("x.npy", arr)
        wave.open("x.wav", "wb")
        open("ok.txt", "rb")
        Path("ok").read_text()
        """
    )
    hits = scan_source_for_writes(planted)
    assert len(hits) == 10, hits
    assert not any("ok" in h for h in hits)


def test_fl_script_never_writes_files_and_saves_only_via_cc29():
    src = (PKG_DIR / "fl_script" / "device_FLAssistant.py").read_text(encoding="utf-8")
    assert scan_source_for_writes(src) == []
    assert src.count("FPT_Save") == 1 and "CC_SAVE = 29" in src


# --------------------------------------------------------------------------------------------
# Static policy checks
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "rel",
    [
        "Program Files/Image-Line/FL Studio 2025/FL64.exe",
        "Program Files/Image-Line/FL Studio 2025/Plugins/Fruity/Effects/readme.txt",
        "Program Files (x86)/Image-Line/Shared/Data/x.dat",
        "Program Files/Common Files/Image Line/x.ini",
        "anywhere/plugins/synth.dll",
        "anywhere/plugins/synth.vst3",
        "anywhere/plugins/old.vst",
        "bin/fl64.exe",
        "bin/screensaver.scr",
    ],
)
def test_protected_paths_are_detected(tmp_path, rel):
    protected, reason = is_protected_path(tmp_path / rel)
    assert protected and reason
    res = check_fl_write_allowed(tmp_path / rel)
    assert res["ok"] is False and res["code"] == "FL_FILES_RESTRICTED"


@pytest.mark.parametrize(
    "rel",
    [
        "exports/beat.mid", "cache/meter.json", "fl-studio-assistant/notes.md", "takes/vocal.wav",
        "Documents/Image-Line/FL Studio/Projects/song.flp",
        "Documents/Image-Line/FL Studio/Presets/Plugin presets/Generators/3x Osc/lead.fst",
        "Documents/Image-Line/FL Studio/Presets/Channel presets/chan.fsc",
        "Documents/Image-Line/FL Studio/Presets/x.fnv",
        "Documents/Image-Line/FL Studio/Settings/Hardware/FLAssistant/device_FLAssistant.py",
        "Documents/Image-Line/FL Studio/Projects/Templates/Jarvis/Jarvis.flp",
        "Music/FL Data/Audio/Recorded/take.wav",
    ],
)
def test_user_content_paths_are_allowed(tmp_path, rel):
    assert check_fl_write_allowed(tmp_path / rel)["ok"] is True


def test_policy_reports_new_boundary():
    pol = get_safety_policy()
    assert pol["audit_hook_active"] is True
    assert pol["read_only_on_fl_install"] is True and pol["read_only_on_fl_files"] is False
    assert pol["protected_extensions"] == [".dll", ".exe", ".scr", ".vst", ".vst3"]
    assert "confirmation" in pol["save_command"] and "Program Files" in pol["policy"]


# --------------------------------------------------------------------------------------------
# SafeIO + runtime audit hook
# --------------------------------------------------------------------------------------------


def test_safeio_writes_normal_files(tmp_path):
    d = safe_mkdir(tmp_path / "out" / "sub")
    safe_write_text(d / "a.txt", "hello")
    safe_write_bytes(d / "b.bin", b"\x00\x01")
    with safe_open_write(d / "c.bin") as fh:
        fh.write(b"abc")
    safe_copy(d / "a.txt", d / "a_copy.txt")
    assert (d / "a_copy.txt").read_text() == "hello" and (d / "c.bin").read_bytes() == b"abc"
    with safe_temp_path(".wav") as p:
        assert p.exists() and p.suffix == ".wav"
        kept = p
    assert not kept.exists()


def test_safeio_refuses_install_folder_and_binaries(tmp_path):
    install = tmp_path / "Program Files" / "Image-Line" / "FL Studio 2025"
    with pytest.raises(FLWriteBlocked):
        safe_write_bytes(install / "x.wav", b"data")
    with pytest.raises(FLWriteBlocked):
        safe_write_bytes(tmp_path / "patched.dll", b"MZ")
    src = tmp_path / "src.txt"
    safe_write_text(src, "x")
    with pytest.raises(FLWriteBlocked):
        safe_copy(src, install / "copy.txt")
    assert not (tmp_path / "Program Files").exists() and not (tmp_path / "patched.dll").exists()


def test_safeio_writes_fl_user_content(tmp_path):
    user = tmp_path / "Documents" / "Image-Line" / "FL Studio"
    safe_write_bytes(safe_mkdir(user / "Projects") / "song.flp", b"FLhd")
    safe_write_bytes(safe_mkdir(user / "Presets" / "Plugin presets") / "lead.fst", b"FLhd")
    safe_write_text(safe_mkdir(user / "Settings" / "Hardware" / "FLAssistant") / "device_FLAssistant.py", "# x")
    with open(user / "Projects" / "raw.flp", "wb") as fh:  # raw writes are allowed by the hook too
        fh.write(b"FLhd")
    assert (user / "Projects" / "song.flp").read_bytes() == b"FLhd" and (user / "Projects" / "raw.flp").exists()


def test_audit_hook_blocks_raw_writes_that_bypass_safeio(tmp_path):
    # Raw builtins — exactly what a careless future feature might do.
    pf = tmp_path / "Program Files"
    pf.mkdir()
    with pytest.raises(PermissionError):
        os.mkdir(pf / "Image-Line")
    with pytest.raises(PermissionError):
        os.makedirs(tmp_path / "Program Files (x86)" / "Image-Line" / "FL Studio 21")
    with pytest.raises(PermissionError):
        open(tmp_path / "FL64.exe", "wb")  # noqa: SIM115
    with pytest.raises(PermissionError):
        os.open(str(tmp_path / "plugin.dll"), os.O_WRONLY | os.O_CREAT)
    with pytest.raises(PermissionError):
        open(tmp_path / "synth.vst3", "ab")  # noqa: SIM115
    assert not (pf / "Image-Line").exists() and not (tmp_path / "FL64.exe").exists()


def test_registered_relocated_root_is_read_only(tmp_path):
    relocated = tmp_path / "MyMusicData" / "Recorded"
    relocated.mkdir(parents=True)
    take = relocated / "vocal_take.wav"
    take.write_bytes(b"RIFFdata")  # created BEFORE the folder becomes protected
    outside = tmp_path / "outside.txt"
    outside.write_text("x")

    assert register_protected_root(relocated)["ok"] is True
    assert take.read_bytes() == b"RIFFdata"  # reading stays allowed
    with open(take, "rb") as fh:
        assert fh.read(4) == b"RIFF"

    with pytest.raises(PermissionError):
        open(take, "ab")  # noqa: SIM115
    with pytest.raises(PermissionError):
        open(take, "r+b")  # noqa: SIM115
    with pytest.raises(PermissionError):
        os.remove(take)
    with pytest.raises(PermissionError):
        os.rename(take, tmp_path / "moved.wav")  # moving a take OUT is also a modification
    with pytest.raises(PermissionError):
        os.rename(outside, relocated / "in.txt")
    with pytest.raises(PermissionError):
        shutil.copyfile(outside, relocated / "copy.txt")
    with pytest.raises(PermissionError):
        shutil.rmtree(relocated)
    assert take.exists() and take.read_bytes() == b"RIFFdata"


def test_env_extra_protected_dirs(tmp_path, monkeypatch):
    extra = tmp_path / "CustomUserData"
    extra.mkdir()
    monkeypatch.setenv("FLA_EXTRA_PROTECTED_DIRS", str(extra))
    assert is_protected_path(extra / "a.txt")[0] is True
    with pytest.raises(PermissionError):
        open(extra / "a.txt", "w")  # noqa: SIM115


def test_overly_broad_roots_are_refused():
    import tempfile

    for broad in (Path.home(), Path(tempfile.gettempdir()), Path(Path.home().anchor)):
        res = register_protected_root(broad)
        assert res["ok"] is False and res["code"] == "ROOT_TOO_BROAD"


def test_hook_is_installed_on_package_import_in_fresh_process(tmp_path):
    target = tmp_path / "Program Files" / "Image-Line" / "x.txt"
    code = textwrap.dedent(
        f"""
        import fl_assistant, os
        try:
            os.makedirs({str(target.parent)!r})
        except PermissionError:
            print("BLOCKED")
        else:
            print("WROTE")
        """
    )
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_DIR), capture_output=True, text=True, env=env, timeout=60)
    assert proc.stdout.strip() == "BLOCKED", proc.stdout + proc.stderr
    assert not target.parent.exists()


def test_installer_deploys_into_fl_user_hardware_dir(tmp_path, monkeypatch):
    from fl_assistant import installer

    hw = tmp_path / "Documents" / "Image-Line" / "FL Studio" / "Settings" / "Hardware"
    hw.mkdir(parents=True)
    monkeypatch.setattr(installer, "detect_fl_studio", lambda: {"hardware_dir": str(hw)})
    res = installer.install_fl_script()  # auto-detected, no custom path
    target = hw / "FLAssistant" / "device_FLAssistant.py"
    assert res["ok"] is True and Path(res["installed_path"]) == target
    assert target.read_bytes() == installer.SOURCE_SCRIPT.read_bytes()
    again = installer.install_fl_script()  # re-install / update overwrites cleanly
    assert again["ok"] is True


def test_installer_refuses_program_install_folder(tmp_path, monkeypatch):
    from fl_assistant import installer

    res = installer.install_fl_script(custom_hardware_dir=str(tmp_path / "Program Files" / "Image-Line" / "FL Studio" / "Hardware"))
    assert res["ok"] is False and res["code"] == "FL_FILES_RESTRICTED"
    assert not (tmp_path / "Program Files").exists()
    monkeypatch.setattr(installer, "detect_fl_studio", lambda: {"hardware_dir": None})
    assert installer.install_fl_script()["code"] == "FL_NOT_FOUND"


def test_connectors_refuse_protected_config_path(tmp_path):
    from fl_assistant.connectors import install_ai_clients

    bad = tmp_path / "Program Files" / "Image-Line" / "mcp.json"
    res = install_ai_clients(apply=True, paths_override={"x": bad})
    assert res["ok"] is False and res["clients"]["x"]["code"] == "FL_FILES_RESTRICTED"
    assert not bad.parent.exists()


def test_reentrancy_guard_keeps_hook_quiet_for_reads(tmp_path):
    p = tmp_path / "plain.txt"
    p.write_text("abc")
    for _ in range(200):
        assert p.read_text() == "abc"
    assert safety.audit_hook_installed()
