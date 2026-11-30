@echo off
chcp 65001 >nul
setlocal DisableDelayedExpansion
set "bioacoustic_start=%~dp0targets\BIO_ACOUSTIC_WINDOWS_DEV\START_WINDOWS.cmd"
set "bioacoustic_panel=%~dp0tools\open_project_windows.ps1"
set "bioacoustic_ps=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
if /i "%~1"=="--check-launcher" goto check_panel
if not "%~1"=="" goto windows
if not exist "%bioacoustic_panel%" goto missing
start "" "%bioacoustic_ps%" -NoProfile -STA -WindowStyle Hidden -ExecutionPolicy Bypass -File "%bioacoustic_panel%"
exit /b %errorlevel%

:check_panel
if not exist "%bioacoustic_panel%" goto missing
"%bioacoustic_ps%" -NoProfile -STA -ExecutionPolicy Bypass -File "%bioacoustic_panel%" -Check
exit /b %errorlevel%

:windows
if not exist "%bioacoustic_start%" goto missing
"%bioacoustic_start%" %*

:missing
echo Thiếu tệp BIO-ACOUSTIC. Hãy đặt nút mở này trong thư mục dự án.
pause
exit /b 2
