@echo off
setlocal
cd /d "%~dp0.." || exit /b 1

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" if defined VIRTUAL_ENV set "PY=%VIRTUAL_ENV%\Scripts\python.exe"
if not exist "%PY%" if defined CONDA_PREFIX set "PY=%CONDA_PREFIX%\python.exe"
if not exist "%PY%" set "PY=venv\Scripts\python.exe"
if not exist "%PY%" (
    echo No Python environment found. Create .venv or run this file from an activated environment.
    echo See training\README.md for setup instructions.
    pause
    exit /b 1
)

echo Python: "%PY%"
"%PY%" -B -c "from importlib.util import find_spec; import sys; missing = [m for m in ('torch','numpy','PIL','yaml','sklearn') if find_spec(m) is None]; sys.exit('Missing modules: ' + ', '.join(missing) if missing else 0)"
if errorlevel 1 (
    echo Check this Python environment and install training\requirements.txt as shown in training\README.md.
    pause
    exit /b 1
)

"%PY%" -B -u -m training.inference
set "result=%errorlevel%"
if not "%result%"=="0" echo Inference stopped. Check the message above.
pause
exit /b %result%
