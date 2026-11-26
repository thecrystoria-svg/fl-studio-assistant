@echo off
rem One-click installer for FL Studio AI Assistant (runs install.ps1 for this folder only)
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
pause
