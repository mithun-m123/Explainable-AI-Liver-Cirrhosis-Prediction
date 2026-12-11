@echo off
title LiverAI - Starting...

set ROOT=%~dp0
set PY=C:\Users\mithu\AppData\Local\Programs\Python\Python311\python.exe

echo.
echo  ============================================
echo   LiverAI - Explainable AI Liver Prediction
echo  ============================================
echo.
echo  Starting Backend  (http://localhost:8000)
echo  Starting Frontend (http://localhost:3000)
echo.
echo  Press Ctrl+C in either window to stop.
echo  ============================================
echo.

:: Start backend in a new window
start "LiverAI Backend (port 8000)" cmd /k "cd /d "%ROOT%backend" && "%PY%" -m uvicorn main:app --host 0.0.0.0 --port 8000"

:: Wait 3 seconds so backend gets a head start
timeout /t 3 /nobreak >nul

:: Start frontend in a new window
start "LiverAI Frontend (port 3000)" cmd /k "cd /d "%ROOT%frontend" && npm start"

echo  Both servers launched in separate windows.
echo  Frontend will open in your browser automatically.
echo.
pause
