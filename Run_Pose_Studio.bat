@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\pose-studio.exe" (
    echo Install Pose Studio from this folder with .venv\Scripts\python.exe -m pip install -e ".[studio]"
    pause
    exit /b 1
)
".venv\Scripts\pose-studio.exe" %*
if errorlevel 1 pause
