@echo off
REM ===========================================================================
REM  Local flow runner. Called by Task Scheduler; replaces the old
REM  trigger_auction.cmd / trigger_pullback.cmd, which only DISPATCHED the
REM  cloud workflow. Since 2026-09-12 every pipeline runs on this machine and
REM  the repo is version control only, so there is nothing to dispatch.
REM
REM  Usage:  run_local.cmd breakout | pullback | sync
REM          sync = only pull what the cloud produced; runs no flow.
REM          events = archive the short-lived event data (tools/archive_events.py).
REM
REM  Keep this file PURE ASCII. cmd.exe reads .cmd in the OEM code page, so
REM  Chinese comments become mojibake and any echo of them prints garbage.
REM
REM  WHY --if-needed:
REM  The task retries every 15 minutes across the whole window because the
REM  laptop may be asleep at any given instant (2026-08-27: it was, and that
REM  day's mail never went out). Retrying means the entry point MUST be
REM  idempotent, otherwise a finished flow gets re-run -- and re-mailed --
REM  every 15 minutes. local_run.py --if-needed checks today's run_meta and
REM  exits 0 when the line is already done.
REM
REM  WHY AN ABSOLUTE PYTHON PATH:
REM  This box has three pythons on PATH: 3.11 (the real one), 3.14, and the
REM  WindowsApps stub that opens the Microsoft Store instead of running code.
REM  A scheduled task does not necessarily inherit the interactive PATH
REM  order, so resolve 3.11 explicitly and only fall back to PATH.
REM
REM  Timestamps in the log are BEIJING time (UTC+8), like everything else the
REM  console shows. The [yyyy-MM-ddTHH:mm:ss] shape must stay: gui/simple.py
REM  splits the log into runs on that exact pattern.
REM
REM  Log: tools/local_flow_<flow>.log (gitignored). One file per flow: while
REM  a long flow (pullback waits until 17:58 to mail) holds its log open,
REM  a second cmd cannot append to the same file ("being used by another
REM  process") and the other tasks would silently not run at all.
REM
REM  WHY THE BUSY-LOG FALLBACK:
REM  The same thing happens within ONE flow when a run hangs: 2026-09-29 a
REM  breakout run hung for 14 hours and held local_flow_breakout.log open, so
REM  every later trigger failed to append, python never started, and the task
REM  still reported exit 0 (lesson 43). If the header line cannot be written,
REM  switch to local_flow_<flow>_busy.log, and if that is held too, to a
REM  timestamped one. local_run.py then takes over the stuck instance itself.
REM ===========================================================================
setlocal
set "ROOT=%~dp0.."
set "FLOW=%~1"
if "%FLOW%"=="" set "FLOW=breakout"
set "LOG=%~dp0local_flow_%FLOW%.log"

set "PY=C:\Users\xueji\AppData\Local\Programs\Python\Python311\python.exe"
if not exist "%PY%" set "PY=python"

REM Python defaults to the ANSI code page when stdout is a pipe; the log
REM would fill with mojibake and UnicodeEncodeError tracebacks.
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"

for /f "delims=" %%i in ('powershell -NoProfile -Command "(Get-Date).ToUniversalTime().AddHours(8).ToString('s')"') do set "NOW=%%i"
(echo [%NOW%] === run_local %FLOW% ===) >> "%LOG%" 2>nul || call :busylog

cd /d "%ROOT%"
if /i "%FLOW%"=="sync" (
  "%PY%" src\local_run.py --sync >> "%LOG%" 2>&1
) else if /i "%FLOW%"=="events" (
  "%PY%" tools\archive_events.py --if-needed >> "%LOG%" 2>&1
) else if /i "%FLOW%"=="model4" (
  "%PY%" src\model4_daily.py --if-needed >> "%LOG%" 2>&1
) else (
  "%PY%" src\local_run.py --flow %FLOW% --if-needed >> "%LOG%" 2>&1
)
set "RC=%ERRORLEVEL%"

for /f "delims=" %%i in ('powershell -NoProfile -Command "(Get-Date).ToUniversalTime().AddHours(8).ToString('s')"') do set "NOW=%%i"
echo [%NOW%] === run_local %FLOW% exit=%RC% === >> "%LOG%"
exit /b %RC%

:busylog
REM Main log is held by a hung run (see header). Try the _busy log, then a
REM timestamped one; either way write the run header so the GUI can split runs.
set "LOG=%~dp0local_flow_%FLOW%_busy.log"
(echo [%NOW%] === run_local %FLOW% === main log is held by another process) >> "%LOG%" 2>nul && goto :eof
set "STAMP=%NOW::=%"
set "LOG=%~dp0local_flow_%FLOW%_%STAMP%.log"
echo [%NOW%] === run_local %FLOW% === main and busy logs are held >> "%LOG%"
goto :eof
