# FL Studio AI Assistant - one-click Windows installer
# Usage: double-click install.bat, or run:  powershell -ExecutionPolicy Bypass -File .\install.ps1
# Options: -Voice (adds offline "Hey Studio" voice), -Loopback (adds live master metering), -Yes (no questions)

param(
    [switch]$Voice,
    [switch]$Loopback,
    [switch]$Yes
)

$ErrorActionPreference = "Stop"
Set-Location -Path $PSScriptRoot

function Step($text) { Write-Host "`n==> $text" -ForegroundColor Cyan }
function Ok($text)   { Write-Host "    $text" -ForegroundColor Green }
function Warn($text) { Write-Host "    $text" -ForegroundColor Yellow }
function Ask($question) {
    if ($Yes) { return $true }
    $answer = Read-Host "$question [y/N]"
    return $answer -match '^(y|yes)$'
}

# 1. Find Python 3.11+
Step "Checking Python (3.11 or newer)"
$pyExe = $null
$pyArgs = @()
$version = $null
foreach ($candidate in @(@("py", "-3.13"), @("py", "-3.12"), @("py", "-3.11"), @("python"))) {
    $exe = $candidate[0]
    $pre = @()
    if ($candidate.Count -gt 1) { $pre = @($candidate[1..($candidate.Count - 1)]) }
    if (-not (Get-Command $exe -ErrorAction SilentlyContinue)) { continue }
    try {
        $v = & $exe @pre -c "import sys; print('%d.%d' % sys.version_info[:2])" 2>$null
        if ($LASTEXITCODE -eq 0 -and $v -and ([version]$v -ge [version]"3.11")) { $pyExe = $exe; $pyArgs = $pre; $version = $v; break }
    } catch { }
}
if (-not $pyExe) {
    Warn "Python 3.11+ was not found."
    Warn "Install it with:  winget install Python.Python.3.13   (or from https://www.python.org/downloads/)"
    exit 1
}
Ok "Using $pyExe $($pyArgs -join ' ') (Python $version)"

# 2. Virtual environment
Step "Creating virtual environment in .venv"
if (-not (Test-Path ".venv\Scripts\python.exe")) {
    & $pyExe @pyArgs -m venv .venv
    if ($LASTEXITCODE -ne 0) { Warn "Could not create .venv"; exit 1 }
}
$venvPy = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
& $venvPy -m pip install --upgrade pip --quiet
Ok ".venv ready"

# 3. Install the package
$extras = @()
if ($Voice -or (Ask "Install offline 'Hey Studio' voice control? (downloads faster-whisper, ~200 MB)")) { $extras += "voice" }
if ($Loopback -or (Ask "Install live master loopback metering? (pyaudiowpatch)")) { $extras += "loopback" }
$spec = if ($extras.Count -gt 0) { ".[" + ($extras -join ",") + "]" } else { "." }
Step "Installing fl-studio-assistant $spec"
& $venvPy -m pip install -e $spec
if ($LASTEXITCODE -ne 0) { Warn "pip install failed - see the messages above."; exit 1 }
Ok "Package installed"

# 4. loopMIDI (two virtual MIDI ports)
Step "Checking loopMIDI"
$loopMidi = Get-Command loopMIDI.exe -ErrorAction SilentlyContinue
if (-not $loopMidi -and -not (Test-Path "${env:ProgramFiles(x86)}\Tobias Erichsen\loopMIDI\loopMIDI.exe")) {
    if ((Get-Command winget -ErrorAction SilentlyContinue) -and (Ask "loopMIDI not found. Install it now with winget?")) {
        winget install --id TobiasErichsen.loopMIDI -e
    } else {
        Warn "Install loopMIDI later: https://www.tobias-erichsen.de/software/loopmidi.html"
    }
} else { Ok "loopMIDI found" }
Warn "In loopMIDI create TWO ports named exactly:  FLA-Cmd  and  FLA-State"

# 5. FL Studio controller script
Step "Installing the FL Studio controller script"
& $venvPy -m fl_assistant.installer

# 6. Connect Claude Desktop / Claude Code / Antigravity
if (Ask "Register the MCP server in Claude Desktop, Claude Code and Antigravity now? (backs up existing configs)") {
    & $venvPy -m fl_assistant.cli connect-ai --apply
}

# 7. Health check
Step "Running setup check"
& $venvPy -m fl_assistant.cli brief

Write-Host "`nDone!" -ForegroundColor Green
Write-Host "Next:"
Write-Host "  1. FL Studio -> F10 -> MIDI: Input 'FLA-Cmd' (Enable, Controller type 'FL Studio AI Assistant'),"
Write-Host "     Output 'FLA-State', same Port number for both."
Write-Host "  2. Start the dashboard:   .\start-dashboard.bat   (opens http://127.0.0.1:8765)"
Write-Host "  3. Restart Claude Desktop / Antigravity to load the new tools."
