@echo off
rem Builds what is handed out: dist\iamule-<version>-windows-x64.zip (and dist\SHA256SUMS) with iamule.exe (CPU, which
rem relays to the GPU build when the PC has an NVIDIA GPU that fits), iamule-app.exe (the
rem desktop app), iamule-cuda12.exe (the GPU build) and the folders cuda\ (NVIDIA's cuBLAS and
rem cuRAND DLLs) and ggml\ (llama.cpp's Vulkan backend and CPU variants), so that nothing
rem is downloaded after installing. Needs what build-cuda.bat needs (a CUDA Toolkit 12.8,
rem which it finds by itself). If IAMULE_RELEASE_URL is set (the folder the files will be published in,
rem without a trailing slash), iamule.exe downloads the GPU build from there when it is
rem missing or is not this version's.
setlocal
cd /d "%~dp0"

if defined RUSTFLAGS (
  echo RUSTFLAGS is set: the release must be built for baseline x86-64.
  exit /b 1
)
rem The update test's local server and throwaway key must never reach a release.
if defined IAMULE_UPDATE_TEST_ORIGIN goto :update_test
if defined IAMULE_UPDATE_TEST_KEY goto :update_test

call "%~dp0build-cuda.bat"
if errorlevel 1 (
  echo build-cuda.bat failed.
  exit /b 1
)

if exist dist rmdir /s /q dist
mkdir dist
copy /y target-cuda\release\iamule.exe dist\iamule-cuda12.exe >nul
if errorlevel 1 exit /b 1

rem iamule.exe pins the GPU build by size and SHA-256 (lowercase) when it is compiled.
for /f %%i in ('powershell -NoProfile -Command "(Get-Item dist\iamule-cuda12.exe).Length"') do set "IAMULE_CUDA12_SIZE=%%i"
for /f %%i in ('powershell -NoProfile -Command "(Get-FileHash -Algorithm SHA256 dist\iamule-cuda12.exe).Hash.ToLower()"') do set "IAMULE_CUDA12_SHA256=%%i"
if not defined IAMULE_CUDA12_SIZE exit /b 1
if not defined IAMULE_CUDA12_SHA256 exit /b 1
echo iamule-cuda12.exe: %IAMULE_CUDA12_SIZE% bytes, SHA-256 %IAMULE_CUDA12_SHA256%

rem Own target dir: the everyday target\release\iamule.exe must not end up pinned to this GPU build.
call cargo build --release --package iamule --package iamule-desktop --target-dir target-release
if errorlevel 1 exit /b 1
copy /y target-release\release\iamule.exe dist\iamule.exe >nul
copy /y target-release\release\iamule-app.exe dist\iamule-app.exe >nul
if errorlevel 1 exit /b 1
rem The pinned GPU libraries, verified, cached in target-release\bundle (not in dist, which is rebuilt).
target-release\release\iamule.exe bundle --dir target-release\bundle
if errorlevel 1 exit /b 1
xcopy /e /i /y target-release\bundle\cuda dist\cuda >nul
if errorlevel 1 exit /b 1
xcopy /e /i /y target-release\bundle\ggml dist\ggml >nul
if errorlevel 1 exit /b 1
copy /y packaging\windows\install.cmd dist\install.cmd >nul
if errorlevel 1 exit /b 1
copy /y packaging\windows\install.ps1 dist\install.ps1 >nul
if errorlevel 1 exit /b 1
copy /y packaging\windows\uninstall.ps1 dist\uninstall.ps1 >nul
if errorlevel 1 exit /b 1
copy /y packaging\windows\firewall.ps1 dist\firewall.ps1 >nul
if errorlevel 1 exit /b 1

for /f %%v in ('powershell -NoProfile -Command "(Select-String -Path Cargo.toml -Pattern '^version = ')[0].Line -replace '[^0-9.]',''"') do set "VERSION=%%v"
if not defined VERSION (
  echo The workspace version was not found in Cargo.toml.
  exit /b 1
)
set "ZIP=dist\iamule-%VERSION%-windows-x64.zip"
rem bsdtar: Compress-Archive is far too slow with ~900 MB of DLLs.
tar.exe -a -c -f "%ZIP%" -C dist iamule.exe iamule-app.exe iamule-cuda12.exe install.cmd install.ps1 uninstall.ps1 firewall.ps1 cuda ggml
if errorlevel 1 exit /b 1
rem The "Next, Next" installer of the same files (skipped, with a warning, without Inno Setup).
powershell -NoProfile -ExecutionPolicy Bypass -File packaging\windows\build-setup.ps1 -Version %VERSION% -Arch x64
if errorlevel 1 exit /b 1
rem SHA256SUMS: one line per zip and setup.exe, as sha256sum prints it ("<hash>  <name>"), in LF.
powershell -NoProfile -Command "$lines = Get-ChildItem dist\*.zip, dist\*-setup.exe | ForEach-Object { '{0}  {1}' -f (Get-FileHash -Algorithm SHA256 $_.FullName).Hash.ToLower(), $_.Name }; [IO.File]::WriteAllText('dist\SHA256SUMS', (($lines -join [char]10) + [char]10), [Text.UTF8Encoding]::new($false))"
if errorlevel 1 exit /b 1
for /f %%i in ('powershell -NoProfile -Command "(Get-Item '%ZIP%').Length"') do echo Size: %%i bytes
echo Ready: %ZIP%
exit /b 0

:update_test
echo IAMULE_UPDATE_TEST_ORIGIN or IAMULE_UPDATE_TEST_KEY is set: a release must check updates against GitHub and the release key.
exit /b 1
