@echo off
setlocal
set "TELEMETRY_PY=%~1"
set "TELEMETRY_PORT=%~2"
if not defined TELEMETRY_PORT set "TELEMETRY_PORT=8501"
if defined TELEMETRY_PY goto run_demo
if exist "%~dp0.venv\Scripts\python.exe" set "TELEMETRY_PY=%~dp0.venv\Scripts\python.exe"
if defined TELEMETRY_PY goto run_demo
if exist "D:\Anaconda3\envs\chengxu\python.exe" set "TELEMETRY_PY=D:\Anaconda3\envs\chengxu\python.exe"
if not defined TELEMETRY_PY set "TELEMETRY_PY=python"
:run_demo
"%TELEMETRY_PY%" -B "%~dp0launch_demo.py" --port "%TELEMETRY_PORT%"
exit /b %errorlevel%
