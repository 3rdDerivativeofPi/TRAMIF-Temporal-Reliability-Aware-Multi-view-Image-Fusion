@echo off
setlocal
if "%~1"=="train" goto start
if "%~1"=="inference" goto start
echo Open run_training.bat or run_inference.bat.
exit /b 1

:start
rem Use uv when installed, otherwise keep a verified portable copy for this user.
set "UV=uv.exe"
where.exe /q "$PATH:uv.exe" && goto launch
set "TOOLS=%LOCALAPPDATA%\TRAMIF\uv-0.11.11"
set "UV=%TOOLS%\uv.exe"
if exist "%UV%" goto launch
echo Downloading uv for Windows x64...
if not exist "%TOOLS%" mkdir "%TOOLS%" || exit /b 1
set "ZIP=%TOOLS%\uv.zip"
set "HASH=2f75a0db2c3530b6b3c24434dc38137f61ff1f4e5f2d7b4ddc5bcd142cf58b65"
curl.exe -fLsS --retry 2 "https://github.com/astral-sh/uv/releases/download/0.11.11/uv-x86_64-pc-windows-msvc.zip" -o "%ZIP%" || exit /b 1
certutil.exe -hashfile "%ZIP%" SHA256 | findstr.exe /i /x "%HASH%" >nul
if errorlevel 1 (
    echo Could not verify uv.zip. Download stopped.
    exit /b 1
)
tar.exe -xf "%ZIP%" -C "%TOOLS%" uv.exe || exit /b 1

:launch
rem PyTorch 2.8 with CUDA 12.8 requires a compatible NVIDIA driver.
set "BACKEND=cpu"
for /f "tokens=1 delims=." %%D in ('nvidia-smi.exe --query-gpu^=driver_version --format^=csv^,noheader 2^>nul') do if %%D GEQ 571 set "BACKEND=cu128"
echo Starting %~1 (%BACKEND%). First run may download Python and PyTorch.
"%UV%" run --isolated --no-config --python 3.12 --with-requirements src/training/requirements.txt --index https://download.pytorch.org/whl/%BACKEND% python -B -u -m src.training.%~1
exit /b %errorlevel%
