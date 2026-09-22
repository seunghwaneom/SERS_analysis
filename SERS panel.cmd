@echo off
setlocal
cd /d "%~dp0"
set "SERS_PANEL_PYTHON=%~dp0.venv-panel\Scripts\python.exe"
if not defined SERS_PANEL_PORT set "SERS_PANEL_PORT=5006"
if not exist "%SERS_PANEL_PYTHON%" (
    echo Create the Panel environment first. See docs\PANEL.md.
    pause
    exit /b 1
)

rem With explicit arguments the caller owns the port choice.
if not "%~1"=="" goto run

rem Find who already listens on the default port: "PID|1" when it is this
rem project's Panel server, "PID|0" for another program, nothing when free.
set "SERS_PORT_OWNER="
for /f "usebackq delims=" %%O in (`powershell -NoProfile -Command "$c = Get-NetTCPConnection -LocalPort %SERS_PANEL_PORT% -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1; if ($c) { $p = Get-CimInstance Win32_Process -Filter ('ProcessId=' + $c.OwningProcess); $own = [int]($p.CommandLine -like '*SERS data analysis panel.py*'); Write-Output ('{0}|{1}' -f $c.OwningProcess, $own) }"`) do set "SERS_PORT_OWNER=%%O"
if not defined SERS_PORT_OWNER goto run

for /f "tokens=1,2 delims=|" %%A in ("%SERS_PORT_OWNER%") do (
    set "SERS_PORT_PID=%%A"
    set "SERS_PORT_OURS=%%B"
)
if "%SERS_PORT_OURS%"=="1" goto already_running

echo Port %SERS_PANEL_PORT% is used by another program (PID %SERS_PORT_PID%).
echo Close that program, or start the Panel on another port, for example:
echo     "%~nx0" --port 5010
pause
exit /b 1

:already_running
echo A SERS Panel server is already running on port %SERS_PANEL_PORT% (PID %SERS_PORT_PID%).
echo It keeps the code it was started with; restart it to use the current version.
choice /c YN /m "Stop it and start a fresh server (Y), or open the running one (N)"
if errorlevel 2 (
    start "" "http://127.0.0.1:%SERS_PANEL_PORT%/"
    exit /b 0
)
taskkill /PID %SERS_PORT_PID% /T /F >nul
if errorlevel 1 (
    echo Could not stop PID %SERS_PORT_PID%.
    pause
    exit /b 1
)

:run
if "%~1"=="" (
    "%SERS_PANEL_PYTHON%" "%~dp0SERS data analysis panel.py" --port %SERS_PANEL_PORT%
) else (
    "%SERS_PANEL_PYTHON%" "%~dp0SERS data analysis panel.py" %*
)
if errorlevel 1 (
    echo.
    echo The Panel server stopped with an error. Read the message above.
    pause
    exit /b 1
)
