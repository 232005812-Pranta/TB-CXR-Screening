@echo off
REM Starts the TB screening web demo and opens it in the browser. Keep this window open during the demo.
cd /d "%~dp0"
set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY if exist "..\.venv-amd\Scripts\python.exe" set "PY=..\.venv-amd\Scripts\python.exe"
if not defined PY (
  echo Python environment not found. Run SETUP_LAPTOP.bat first.
  pause
  exit /b 1
)
title TB X-ray Screening demo - keep this window open, close it to stop
"%PY%" code\app.py
echo.
echo The demo has stopped. If you saw an error above, take a photo of it.
pause
