@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0"
if errorlevel 1 exit /b 2
call START_WINDOWS.cmd --select-camera
set "bio_status=%errorlevel%"
popd
exit /b %bio_status%
