@echo off
rem Installs IAMule for the current user. Double-click, or run from a terminal.
if not exist "%~dp0iamule.exe" (
  echo Extract the whole zip to a folder first, then run install.cmd from that folder.
  pause
  exit /b 1
)
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
rem 2: the person gave up in the wizard, which said so.
if "%errorlevel%"=="2" (
  echo.
  pause
  exit /b 2
)
if errorlevel 1 (
  echo.
  echo The installation failed. See the message above.
  pause
  exit /b 1
)
echo.
pause
