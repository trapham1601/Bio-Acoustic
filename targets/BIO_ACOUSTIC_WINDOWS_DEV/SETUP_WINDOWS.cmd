@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.11 -m venv .venv
    if errorlevel 1 exit /b 2
)
if not defined BIO_ACOUSTIC_INSTALL_DEVICE set "BIO_ACOUSTIC_INSTALL_DEVICE=auto"
".venv\Scripts\python.exe" -B tools\setup_windows_runtime.py --device "%BIO_ACOUSTIC_INSTALL_DEVICE%"
if errorlevel 1 exit /b 2
if not exist ".venv-piper\Scripts\python.exe" (
    py -3.11 -m venv .venv-piper
    if errorlevel 1 exit /b 2
)
".venv-piper\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel --index-url https://pypi.org/simple
if errorlevel 1 exit /b 2
".venv-piper\Scripts\python.exe" -m pip install --disable-pip-version-check --only-binary=:all: piper-tts==1.8.0 --index-url https://pypi.org/simple
if errorlevel 1 exit /b 2
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 exit /b 2
".venv-piper\Scripts\python.exe" -m pip check
exit /b %errorlevel%
