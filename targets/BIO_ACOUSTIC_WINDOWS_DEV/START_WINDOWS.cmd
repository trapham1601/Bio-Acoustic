@echo off
setlocal DisableDelayedExpansion
title BIO-ACOUSTIC 2.0 Windows
pushd "%~dp0"
if errorlevel 1 exit /b 2

if /i "%~1"=="--device" if /i "%~2"=="cpu" set "BIO_ACOUSTIC_INSTALL_DEVICE=cpu"
if /i "%~1"=="--device" if /i "%~2"=="cuda" set "BIO_ACOUSTIC_INSTALL_DEVICE=cuda"
set "PYTHONFAULTHANDLER=1"
call :runtime_ready
if not errorlevel 1 goto launch

echo Preparing BIO-ACOUSTIC for the first run. This step needs Internet access.
call SETUP_WINDOWS.cmd
set "bio_status=%errorlevel%"
if not "%bio_status%"=="0" goto setup_failed
call :runtime_ready
set "bio_status=%errorlevel%"
if not "%bio_status%"=="0" goto setup_failed

:launch
echo Opening BIO-ACOUSTIC Windows Universal - adaptive CPU/CUDA...
".venv\Scripts\python.exe" -B -m bioacoustic.live --config configs/windows_p10_balanced.json --device auto %*
set "bio_status=%errorlevel%"
if "%bio_status%"=="0" goto done
echo BIO-ACOUSTIC stopped with exit code %bio_status%.
pause
goto done

:setup_failed
echo Setup did not finish. Check Python 3.11 and the installation messages above.
pause

:done
popd
exit /b %bio_status%

:runtime_ready
if not exist ".venv\Scripts\python.exe" exit /b 2
if not exist ".venv-piper\Scripts\python.exe" exit /b 2
".venv\Scripts\python.exe" -B -I -c "from importlib.util import find_spec; import sys; sys.exit(not all(map(find_spec, ('torch','torchvision','cv2','numpy','scipy','h5py','soundfile','sounddevice','ultralytics','onnxruntime'))))" >nul 2>&1
if errorlevel 1 exit /b 2
".venv-piper\Scripts\python.exe" -B -I -c "from importlib.util import find_spec; import sys; sys.exit(find_spec('piper') is None or find_spec('onnxruntime') is None)" >nul 2>&1
exit /b %errorlevel%
