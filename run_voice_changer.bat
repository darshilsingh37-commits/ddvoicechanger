@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Virtual environment not found! Run setup.ps1 first.
    pause
    exit /b 1
)
start "" ".venv\Scripts\pythonw.exe" -m src.server
