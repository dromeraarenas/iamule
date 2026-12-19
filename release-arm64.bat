@echo off
rem Builds the Windows ARM release: dist\iamule-<version>-windows-arm64.zip with iamule.exe
rem (CPU, NEON; there is no GPU build for ARM) and its line in dist\SHA256SUMS. Needs the
rem aarch64-pc-windows-msvc Rust target, the MSVC ARM64 build tools component
rem (Microsoft.VisualStudio.Component.VC.Tools.ARM64) and clang (ring and aws-lc-sys need
rem it), and `crt-static` for the target in .cargo\config.toml.
rem
rem NOT RUN YET (see docs\plataformas.md): it compiles nothing on a Windows ARM machine.
setlocal
cd /d "%~dp0"

if defined RUSTFLAGS (
  echo RUSTFLAGS is set: the release must be built for baseline aarch64.
  exit /b 1
)

call cargo build --release --package iamule --package iamule-desktop --target aarch64-pc-windows-msvc --target-dir target-arm64
if errorlevel 1 exit /b 1

for /f %%v in ('powershell -NoProfile -Command "(Select-String -Path crates\iamule-net\src\lib.rs -Pattern 'pub const NETWORK_VERSION.*?([0-9]+[.][0-9]+[.][0-9]+)').Matches[0].Groups[1].Value"') do set "VERSION=%%v"
if not defined VERSION (
  echo NETWORK_VERSION was not found.
  exit /b 1
)
if not exist dist mkdir dist
set "ZIP=dist\iamule-%VERSION%-windows-arm64.zip"
if exist dist\iamule.exe del dist\iamule.exe
copy /y target-arm64\aarch64-pc-windows-msvc\release\iamule.exe dist\iamule.exe >nul
copy /y target-arm64\aarch64-pc-windows-msvc\release\iamule-app.exe dist\iamule-app.exe >nul
copy /y packaging\windows\install.cmd dist\install.cmd >nul
copy /y packaging\windows\install.ps1 dist\install.ps1 >nul
copy /y packaging\windows\uninstall.ps1 dist\uninstall.ps1 >nul
rem No GPU folders: there is no GPU package pinned for ARM.
tar.exe -a -c -f "%ZIP%" -C dist iamule.exe iamule-app.exe install.cmd install.ps1 uninstall.ps1
if errorlevel 1 exit /b 1
powershell -NoProfile -Command "'{0}  {1}' -f (Get-FileHash -Algorithm SHA256 '%ZIP%').Hash.ToLower(), (Split-Path '%ZIP%' -Leaf) | Add-Content -Encoding ascii dist\SHA256SUMS"
if errorlevel 1 exit /b 1
echo Ready: %ZIP%
