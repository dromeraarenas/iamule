@echo off
rem Builds the iamule that also computes on an NVIDIA GPU, into target-cuda\ (the CPU-only
rem build in target\ is left alone). The result runs on any PC: it loads NVIDIA's DLLs
rem only when there is a GPU and they are found (nvcuda.dll from the driver; cublas64_12,
rem cublasLt64_12 and curand64_10 from the CUDA Toolkit or next to the executable), and
rem else computes on the CPU. Building needs the MSVC build tools and the CUDA Toolkit
rem 12.8 (not 13: what CUDA 13 builds needs an NVIDIA driver from 580 on, 12.8's from
rem 570 on); running it needs neither. Extra arguments go to cargo.
setlocal
cd /d "%~dp0"
if not defined ProgramFiles(x86) set "ProgramFiles(x86)=C:\Program Files (x86)"
for /f "usebackq tokens=*" %%i in (`"%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSDIR=%%i"
if not defined VSDIR (
  echo The MSVC build tools were not found.
  exit /b 1
)
call "%VSDIR%\VC\Auxiliary\Build\vcvars64.bat" >nul
rem Find a CUDA Toolkit 12.8 on its own: CUDA_PATH may point to another version (13.x).
set "CUDA_FOUND="
for %%d in ("%IAMULE_CUDA_PATH%" "%CUDA_PATH%" "%CUDA_PATH_V12_8%" "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.8" "C:\tmp\cuda-12.8.1") do (
  if not defined CUDA_FOUND call :try_cuda "%%~d"
)
if not defined CUDA_FOUND (
  echo No CUDA Toolkit 12.8 was found. Looked in IAMULE_CUDA_PATH, CUDA_PATH, CUDA_PATH_V12_8,
  echo "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v12.8" and C:\tmp\cuda-12.8.1.
  echo CUDA 13 does not do: its builds need NVIDIA drivers from 580 on and load cublas64_13.
  echo Install the CUDA Toolkit 12.8, or build a folder from NVIDIA's redistributables: download
  echo the Windows zips of cuda_nvcc, cuda_cudart and cuda_cccl listed in
  echo https://developer.download.nvidia.com/compute/cuda/redist/redistrib_12.8.1.json
  echo ^(under https://developer.download.nvidia.com/compute/cuda/redist/^), unpack them into one
  echo folder and run: set IAMULE_CUDA_PATH=^<that folder^>
  exit /b 1
)
set "CUDA_PATH=%CUDA_FOUND%"
echo Using CUDA 12.8 in %CUDA_PATH%
set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%PATH%"
rem candle-kernels links cudart.lib, which in CUDA 12 is the import library of
rem cudart64_12.dll: link the static runtime under that name instead, so that the
rem executable starts on PCs without CUDA.
if not exist target-cuda\cudart-static mkdir target-cuda\cudart-static
copy /y "%CUDA_PATH%\lib\x64\cudart_static.lib" target-cuda\cudart-static\cudart.lib >nul
if errorlevel 1 (
  echo cudart_static.lib was not found in %CUDA_PATH%\lib\x64.
  exit /b 1
)
set "LIB=%CD%\target-cuda\cudart-static;%CUDA_PATH%\lib\x64;%LIB%"
rem The CUDA headers refuse the traditional MSVC preprocessor.
set "CL=/Zc:preprocessor"
rem The kernels go inside the executable as PTX for this architecture, which the driver
rem also compiles for newer GPUs: 8.6, RTX 30 and later. Older GPUs compute on the CPU.
rem (Built for 7.5, candle's kernels give a wrong text even on an RTX 3060 Ti.)
set "CUDA_COMPUTE_CAP=86"
cargo build --release -p iamule --features cuda --target-dir target-cuda %*
goto :eof

:try_cuda
if "%~1"=="" goto :eof
if not exist "%~1\bin\nvcc.exe" goto :eof
"%~1\bin\nvcc.exe" --version | findstr /c:"release 12.8" >nul
if not errorlevel 1 set "CUDA_FOUND=%~1"
goto :eof
