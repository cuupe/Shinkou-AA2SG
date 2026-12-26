@echo off
powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File "%~dp0install_env.ps1" -Device cuda
set "RESULT=%ERRORLEVEL%"
pause
exit /b %RESULT%
