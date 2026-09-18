@echo off
setlocal
cd /d "%~dp0"
set "SERS_PANEL_PYTHON=%~dp0.venv-panel\Scripts\python.exe"
if not exist "%SERS_PANEL_PYTHON%" (
    echo Create the Panel environment first. See docs\PANEL.md.
    pause
    exit /b 1
)
"%SERS_PANEL_PYTHON%" "%~dp0SERS data analysis panel.py" %*
