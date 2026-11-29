@echo off
setlocal DisableDelayedExpansion
call "%~dp0MO_RUST_WINDOWS.cmd" --select-camera
exit /b %errorlevel%
