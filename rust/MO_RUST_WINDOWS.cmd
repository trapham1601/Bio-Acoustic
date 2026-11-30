@echo off
chcp 65001 >nul
setlocal DisableDelayedExpansion
set "bio_rust_ps=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
set "bio_rust_launcher=%~dp0launcher\start_windows.ps1"

if not "%~2"=="" goto usage
if /i "%~1"=="--check" goto check
if /i "%~1"=="--check-camera" goto check_camera
if /i "%~1"=="--select-camera" goto select_camera
if not "%~1"=="" goto usage

"%bio_rust_ps%" -NoProfile -ExecutionPolicy Bypass -File "%bio_rust_launcher%"
set "bio_rust_exit=%errorlevel%"
if not "%bio_rust_exit%"=="0" pause
exit /b %bio_rust_exit%

:check
"%bio_rust_ps%" -NoProfile -ExecutionPolicy Bypass -File "%bio_rust_launcher%" -Check
exit /b %errorlevel%

:check_camera
"%bio_rust_ps%" -NoProfile -ExecutionPolicy Bypass -File "%bio_rust_launcher%" -CheckCamera
exit /b %errorlevel%

:select_camera
"%bio_rust_ps%" -NoProfile -ExecutionPolicy Bypass -File "%bio_rust_launcher%" -SelectCamera
set "bio_rust_exit=%errorlevel%"
if not "%bio_rust_exit%"=="0" pause
exit /b %bio_rust_exit%

:usage
echo Cách dùng: %~nx0 [--check ^| --check-camera ^| --select-camera] 1>&2
exit /b 2
