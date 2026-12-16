@echo off
setlocal
cd /d "%~dp0"
title InferLab - Local AI Bench
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
    if errorlevel 1 goto failed
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import fastapi, psutil, uvicorn, numpy" >nul 2>&1
if errorlevel 1 (
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
)
if not exist "frontend\dist\index.html" (
    call npm --prefix frontend ci --no-fund --no-audit
    if errorlevel 1 goto failed
    call npm --prefix frontend run build
    if errorlevel 1 goto failed
)
echo Press Ctrl+C to stop InferLab.
"%PY%" -m backend.server --open
if errorlevel 1 goto failed
exit /b 0
:failed
echo Unable to start InferLab. Check the log above and README.md.
pause
exit /b 1
