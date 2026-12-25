@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

rem ---- Optional settings (remove "rem" to enable) ----
rem set GATEWAY_DEFAULT_MODEL=gpt-o3-mini
rem set GATEWAY_TEMPORARY=1
rem set GATEWAY_API_KEY=
rem set GATEWAY_HEADLESS=0
rem set PORT=8000

if "%PORT%"=="" set PORT=8000
set PYTHONUTF8=1
set PYTHON_EXE=C:\env\python-full\python.exe

if not exist "%PYTHON_EXE%" (
    echo Python not found: %PYTHON_EXE%
    pause
    exit /b 1
)

echo Starting Enterprise LLM OpenAI proxy on http://127.0.0.1:%PORT%/v1
echo A browser window will open. If not logged in, please log in there.
echo Press Ctrl+C to stop.
echo.

"%PYTHON_EXE%" llm_gateway.py

echo.
echo Server stopped.
pause
