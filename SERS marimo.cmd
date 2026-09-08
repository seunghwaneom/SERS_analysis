@echo off
setlocal
cd /d "%~dp0"
set "SERS_MARIMO_PYTHON=%~dp0.venv-marimo\Scripts\python.exe"
if not exist "%SERS_MARIMO_PYTHON%" (
    echo Create the marimo environment first. See docs\MARIMO.md.
    pause
    exit /b 1
)
"%SERS_MARIMO_PYTHON%" -m marimo run "%~dp0SERS data analysis marimo.py" --host 127.0.0.1 %*
