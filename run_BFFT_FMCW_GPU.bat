@echo off
REM Launch BFFT_FMCW_GPU with MATLAB Engine DLLs on PATH.
REM Works from project root, or when copied next to the .exe (post-build / Explorer).
setlocal
set "MATLABROOT_R2026b=C:\Program Files\MATLAB\R2026b"
set "MATLABROOT_R2026a=C:\Program Files\MATLAB\R2026a"
set "MATLABROOT_R2025b=C:\Program Files\MATLAB\R2025b"

if defined MATLABROOT if exist "%MATLABROOT%\extern\bin\win64\libMatlabEngine.dll" (
  set "PATH=%MATLABROOT%\extern\bin\win64;%MATLABROOT%\bin\win64;%PATH%"
) else if exist "%MATLABROOT_R2026b%\extern\bin\win64\libMatlabEngine.dll" (
  set "PATH=%MATLABROOT_R2026b%\extern\bin\win64;%MATLABROOT_R2026b%\bin\win64;%PATH%"
) else if exist "%MATLABROOT_R2026a%\extern\bin\win64\libMatlabEngine.dll" (
  set "PATH=%MATLABROOT_R2026a%\extern\bin\win64;%MATLABROOT_R2026a%\bin\win64;%PATH%"
) else if exist "%MATLABROOT_R2025b%\extern\bin\win64\libMatlabEngine.dll" (
  set "PATH=%MATLABROOT_R2025b%\extern\bin\win64;%MATLABROOT_R2025b%\bin\win64;%PATH%"
) else (
  echo ERROR: libMatlabEngine.dll not found under MATLAB R2026b/R2026a/R2025b.
  echo Install MATLAB or add its extern\bin\win64 folder to PATH.
  pause
  exit /b 1
)

cd /d "%~dp0"

if exist "%~dp0BFFT_FMCW_GPU.exe" (
  BFFT_FMCW_GPU.exe %*
  exit /b %ERRORLEVEL%
)
if exist "%~dp0x64\Release\BFFT_FMCW_GPU.exe" (
  pushd "%~dp0x64\Release"
  BFFT_FMCW_GPU.exe %*
  set ERR=%ERRORLEVEL%
  popd
  exit /b %ERR%
)
if exist "%~dp0x64\Debug\BFFT_FMCW_GPU.exe" (
  pushd "%~dp0x64\Debug"
  BFFT_FMCW_GPU.exe %*
  set ERR=%ERRORLEVEL%
  popd
  exit /b %ERR%
)

echo ERROR: BFFT_FMCW_GPU.exe not found. Build Release^|x64 first.
pause
exit /b 1
