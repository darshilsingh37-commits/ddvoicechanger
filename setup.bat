@echo off
cd /d "%~dp0"
echo ============================================
echo   ddvoicechanger - One-Click Windows Setup
echo ============================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
echo.
pause
