@echo off
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m backend.cli %*
) else (
    python -m backend.cli %*
)
exit /b %errorlevel%
