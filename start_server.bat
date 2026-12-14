@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

rem ---- Optional settings (remove "rem" to enable) ----
rem set FORD_LLM_DEFAULT_MODEL=gpt-o3-mini
rem set FORD_LLM_TEMPORARY=1
rem set FORD_LLM_API_KEY=
rem set FORD_LLM_HEADLESS=0
rem set PORT=8000

if "%PORT%"=="" set PORT=8000
set PYTHONUTF8=1
set PYTHON_EXE=C:\env\python-full\python.exe

if not exist "%PYTHON_EXE%" (
    echo Python not found: %PYTHON_EXE%
    pause
    exit /b 1
)

echo Starting FordLLM OpenAI proxy on http://127.0.0.1:%PORT%/v1
echo A browser window will open. If not logged in, please log in there.
echo Press Ctrl+C to stop.
echo.

"%PYTHON_EXE%" ford_openai_proxy.py

echo.
echo Server stopped.
pause
