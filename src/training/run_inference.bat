@echo off
setlocal
pushd "%~dp0..\.." || exit /b 1
call src\training\_run.cmd inference
set "result=%errorlevel%"
popd
pause
exit /b %result%
