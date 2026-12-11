@echo off
REM One-time setup on a new laptop (needs internet, ~10-15 min). Afterwards the demo runs offline.
cd /d "%~dp0"
title TB demo setup
set "PYTHONIOENCODING=utf-8"
REM a real test: the Microsoft Store "python" shortcut exists but does not run
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)" >nul 2>nul
if errorlevel 1 (
  echo.
  echo Python was not found.
  echo Install Python 3.12 from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during install. Then run this file again.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating a private Python environment in .venv ...
  python -m venv .venv || goto :fail
)
echo Installing PyTorch (CPU version) ...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || goto :fail
echo Installing the other packages ...
".venv\Scripts\python.exe" -m pip install -r code\requirements.txt || goto :fail
echo Checking the installation ...
".venv\Scripts\python.exe" -c "import torch, torchvision, torchxrayvision, flask, cv2, sklearn; print('All packages OK, torch', torch.__version__)" || goto :fail
if not exist "model\pspnet_chestxray_best_model_4.pth" (
  echo Downloading the lung segmentation weights ^(about 260 MB, one time only^) ...
  ".venv\Scripts\python.exe" -c "import torchxrayvision as xrv; xrv.baseline_models.chestx_det.PSPNet(cache_dir='model'); print('Lung weights OK')" || goto :fail
)
echo.
echo ============================================
echo  Setup complete. Now double-click START_DEMO.bat
echo ============================================
pause
exit /b 0
:fail
echo.
echo Setup failed. Check the internet connection and run SETUP_LAPTOP.bat again.
pause
exit /b 1
