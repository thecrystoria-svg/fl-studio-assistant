@echo off
rem Starts the offline "Hey Studio" voice loop (needs: install.bat with the voice option)
cd /d "%~dp0"
".venv\Scripts\python.exe" -m fl_assistant.cli voice --device-id 0
pause
