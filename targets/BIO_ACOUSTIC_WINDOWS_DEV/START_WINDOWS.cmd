@echo off
chcp 65001 >nul
setlocal DisableDelayedExpansion
title BIO-ACOUSTIC 2.0 Windows
pushd "%~dp0"
if errorlevel 1 exit /b 2

if /i "%~1"=="--device" if /i "%~2"=="cpu" set "BIO_ACOUSTIC_INSTALL_DEVICE=cpu"
if /i "%~1"=="--device" if /i "%~2"=="cuda" set "BIO_ACOUSTIC_INSTALL_DEVICE=cuda"
set "PYTHONFAULTHANDLER=1"
call :runtime_ready
if not errorlevel 1 goto launch

echo Đang chuẩn bị BIO-ACOUSTIC cho lần chạy đầu tiên. Bước này cần kết nối Internet.
call SETUP_WINDOWS.cmd
set "bio_status=%errorlevel%"
if not "%bio_status%"=="0" goto setup_failed
call :runtime_ready
set "bio_status=%errorlevel%"
if not "%bio_status%"=="0" goto setup_failed

:launch
echo Đang mở BIO-ACOUSTIC Windows Universal - tự động chọn CPU/CUDA...
".venv\Scripts\python.exe" -B -m bioacoustic.live --config configs/windows_p10_balanced.json --device auto %*
set "bio_status=%errorlevel%"
if "%bio_status%"=="0" goto done
echo BIO-ACOUSTIC đã dừng với mã thoát %bio_status%.
pause
goto done

:setup_failed
echo Cài đặt chưa hoàn tất. Kiểm tra Python 3.11 và các thông báo cài đặt ở trên.
pause

:done
popd
exit /b %bio_status%

:runtime_ready
if not exist ".venv\Scripts\python.exe" exit /b 2
if not exist ".venv-piper\Scripts\python.exe" exit /b 2
".venv\Scripts\python.exe" -B -I -c "from importlib.util import find_spec; import sys; sys.exit(not all(map(find_spec, ('torch','torchvision','cv2','numpy','scipy','h5py','soundfile','sounddevice','ultralytics','onnxruntime','PIL'))))" >nul 2>&1
if errorlevel 1 exit /b 2
".venv-piper\Scripts\python.exe" -B -I -c "from importlib.util import find_spec; import sys; sys.exit(find_spec('piper') is None or find_spec('onnxruntime') is None)" >nul 2>&1
exit /b %errorlevel%
