@echo off
rem Double-click this file to start Breast Image Segmentation. The first start also installs what it needs.
setlocal
cd /d "%~dp0"
set "PY=python"
where py >nul 2>nul && set "PY=py -3"
%PY% -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul
if errorlevel 1 (
  echo Python 3.10 or newer is needed. Install it from https://www.python.org/downloads/ and start this file again.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
fc /b requirements.txt ".venv\installed.txt" >nul 2>nul
if errorlevel 1 (
  echo Installing what the app needs. This happens once and takes a few minutes.
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r requirements.txt
  if errorlevel 1 (
    echo The installation did not finish. Check your internet connection and start this file again.
    pause
    exit /b 1
  )
  copy /y requirements.txt ".venv\installed.txt" >nul
)
".venv\Scripts\python.exe" -m breastseg %*
if errorlevel 1 pause
