@echo off
cd /d "%~dp0"

echo ============================================================
echo Starting AI Compliance and Policy Drift Monitor
echo ============================================================
echo.

:: 1. Check if Ollama local service is running on port 11434
echo [1/2] Checking local Ollama service...
curl -s http://localhost:11434/api/tags >nul 2>&1
if %errorlevel% neq 0 (
    echo [!] Ollama is not running on port 11434. Starting Ollama server in background...
    start /min "" ollama serve
    ping 127.0.0.1 -n 4 >nul
) else (
    echo [OK] Local Ollama service is active.
)

echo.
:: 2. Activate Python virtual environment and run Streamlit dashboard
echo [2/2] Launching Streamlit dashboard (browser will open automatically)...
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
    python -m streamlit run ai_studio_code.py --server.headless=false
) else (
    echo [ERROR] Virtual environment not found at .\venv\
    pause
)