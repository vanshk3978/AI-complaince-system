@echo off
cd /d "%~dp0"

echo ============================================================
echo Starting AI Compliance and Policy Drift Monitor (Desktop App)
echo 100%% Offline Mode: Local LLM + Local Embeddings + Local Qdrant
echo ============================================================
echo.

:: Ensure 100% offline execution without internet lookup
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1

:: Activate Python virtual environment and launch native Desktop App
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
    python desktop_app.py
) else (
    echo [ERROR] Virtual environment not found at .\venv\
    pause
)