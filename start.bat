@echo off
setlocal
cd /d "%~dp0"
echo ============================================================
echo   VietDub AI - Khoi dong ung dung Local (Backend + Frontend)
echo ============================================================
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0start.ps1"
if %ERRORLEVEL% neq 0 (
    echo.
    echo [LOI] Khong the khoi dong VietDub AI. Vui long kiem tra thong bao phia tren.
    pause
)
