@echo off
rem Builds the Windows ARM release: dist\iamule-<version>-windows-arm64.zip with iamule.exe
rem (CPU, NEON; there is no GPU build for ARM) and dist\SHA256SUMS. Needs the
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
rem The update test's local server and throwaway key must never reach a release.
if defined IAMULE_UPDATE_TEST_ORIGIN goto :update_test
if defined IAMULE_UPDATE_TEST_KEY goto :update_test

call cargo build --release --package iamule --package iamule-desktop --target aarch64-pc-windows-msvc --target-dir target-arm64
if errorlevel 1 exit /b 1

for /f %%v in ('powershell -NoProfile -Command "(Select-String -Path Cargo.toml -Pattern '^version = ')[0].Line -replace '[^0-9.]',''"') do set "VERSION=%%v"
if not defined VERSION (
  echo The workspace version was not found in Cargo.toml.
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
copy /y packaging\windows\firewall.ps1 dist\firewall.ps1 >nul
rem No GPU folders: there is no GPU package pinned for ARM.
tar.exe -a -c -f "%ZIP%" -C dist iamule.exe iamule-app.exe install.cmd install.ps1 uninstall.ps1 firewall.ps1
if errorlevel 1 exit /b 1
rem The "Next, Next" installer of the same files (skipped, with a warning, without Inno Setup).
powershell -NoProfile -ExecutionPolicy Bypass -File packaging\windows\build-setup.ps1 -Version %VERSION% -Arch arm64
if errorlevel 1 exit /b 1
rem SHA256SUMS: one line per zip and setup.exe in dist (this one and the x64 one, if built), as sha256sum prints it, in LF.
powershell -NoProfile -Command "$lines = Get-ChildItem dist\*.zip, dist\*-setup.exe | ForEach-Object { '{0}  {1}' -f (Get-FileHash -Algorithm SHA256 $_.FullName).Hash.ToLower(), $_.Name }; [IO.File]::WriteAllText('dist\SHA256SUMS', (($lines -join [char]10) + [char]10), [Text.UTF8Encoding]::new($false))"
if errorlevel 1 exit /b 1
echo Ready: %ZIP%
exit /b 0

:update_test
echo IAMULE_UPDATE_TEST_ORIGIN or IAMULE_UPDATE_TEST_KEY is set: a release must check updates against GitHub and the release key.
exit /b 1
