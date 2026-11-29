@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv
    if errorlevel 1 exit /b 2
)
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --no-cache-dir torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu126
if errorlevel 1 exit /b 2
".venv\Scripts\python.exe" -m pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: -r requirements-windows-target.txt
if errorlevel 1 exit /b 2
if not exist ".venv-piper\Scripts\python.exe" (
    py -3.11 -m venv .venv-piper
    if errorlevel 1 exit /b 2
)
".venv-piper\Scripts\python.exe" -m pip install --disable-pip-version-check --no-cache-dir --only-binary=:all: piper-tts==1.8.0
if errorlevel 1 exit /b 2
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 exit /b 2
".venv-piper\Scripts\python.exe" -m pip check
exit /b %errorlevel%
