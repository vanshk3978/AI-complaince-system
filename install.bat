@echo off
setlocal EnableExtensions

rem ============================================================================
rem AI Compliance & Policy Drift Monitor - Automated First-Time Setup Installer
rem Covers ALL required software, runtimes, packages, local AI models & caches.
rem Preserves existing .env, start_app.bat, policies, Qdrant vectors, and DB.
rem ============================================================================

cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"

set "NO_PAUSE=0"
if /i "%~1"=="--no-pause" set "NO_PAUSE=1"

set "PYTHON_STATUS=PENDING"
set "RUNTIME_STATUS=PENDING"
set "DEPS_STATUS=PENDING"
set "ENV_STATUS=PENDING"
set "OLLAMA_STATUS=PENDING"
set "QWEN_STATUS=PENDING"
set "EMBED_STATUS=PENDING"
set "TOKENIZER_STATUS=PENDING"
set "DB_STATUS=PENDING"

echo.
echo ============================================================================
echo   AI Compliance ^& Policy Drift Monitor - Complete Windows Installer
echo ============================================================================
echo   Workspace: "%CD%"
echo.

rem ----------------------------------------------------------------------------
rem 1. PYTHON SETUP (Python 3.9+ / official Python 3.11.9 64-bit Windows)
rem ----------------------------------------------------------------------------
echo [1/7] Checking Python installation ^(3.9+ required^)...

call :FIND_PYTHON
if defined SYS_PYTHON goto :PYTHON_FOUND

echo [!] Python 3.9 or higher was not found on this computer.
echo [INFO] Official Windows installer: python-3.11.9-amd64.exe
set "PY_INSTALLER_URL=https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe"
set "PY_INSTALLER_PATH=%TEMP%\python-3.11.9-amd64.exe"
call :DOWNLOAD_FILE "%PY_INSTALLER_URL%" "%PY_INSTALLER_PATH%"
if errorlevel 1 (
    set "PYTHON_STATUS=ERROR: Failed to download Python 3.11.9 installer"
    echo [ERROR] Could not download Python from %PY_INSTALLER_URL%.
    echo         Download manually from https://www.python.org/downloads/windows/ and check "Add python.exe to PATH".
    goto :FAIL
)

echo.
echo [CONFIRM] Downloaded Python installer to: "%PY_INSTALLER_PATH%"
set "RUN_PY_EXEC="
set /p "RUN_PY_EXEC=Run Python 3.11.9 installer now? (Check 'Add python.exe to PATH') [Y/N]: "
if /i "%RUN_PY_EXEC%"=="y" goto :EXEC_PY_INSTALLER
if /i "%RUN_PY_EXEC%"=="yes" goto :EXEC_PY_INSTALLER

set "PYTHON_STATUS=CANCELLED (Python installer execution declined)"
echo [INFO] Python installation declined. Run "%PY_INSTALLER_PATH%" manually, then re-run install.bat.
goto :FAIL

:EXEC_PY_INSTALLER
echo [INFO] Launching Python 3.11.9 installer... Complete setup and return here.
start "" /wait "%PY_INSTALLER_PATH%" PrependPath=1 Include_pip=1 Include_test=0
del /f /q "%PY_INSTALLER_PATH%" >nul 2>&1

call :FIND_PYTHON
if not defined SYS_PYTHON (
    set "PYTHON_STATUS=ERROR: Compatible Python 3.9+ not found after setup"
    echo [ERROR] Compatible Python was still not detected. Open a new terminal and re-run install.bat.
    goto :FAIL
)

:PYTHON_FOUND
set "PYTHON_STATUS=OK (Python %PY_VER%)"
echo [OK] Compatible Python detected: %PY_VER% ^("%SYS_PYTHON%"^)

rem ----------------------------------------------------------------------------
rem 2. WINDOWS NATIVE RUNTIMES (VC++ 2015-2022 x64 & Microsoft Edge WebView2)
rem ----------------------------------------------------------------------------
:STEP_RUNTIMES
echo.
echo [2/7] Checking Windows runtimes ^(VC++ Redistributable x64 ^& Edge WebView2^)...

set "VC_OK=0"
if exist "%SystemRoot%\System32\vcruntime140.dll" if exist "%SystemRoot%\System32\vcruntime140_1.dll" set "VC_OK=1"
if "%VC_OK%"=="1" goto :CHECK_WEBVIEW2

echo [!] Microsoft Visual C++ 2015-2022 Redistributable ^(x64^) runtime DLLs are missing.
echo     PyTorch and tokenizers require vcruntime140.dll and vcruntime140_1.dll.
set "VC_URL=https://aka.ms/vs/17/release/vc_redist.x64.exe"
set "VC_PATH=%TEMP%\vc_redist.x64.exe"
call :DOWNLOAD_FILE "%VC_URL%" "%VC_PATH%"
if errorlevel 1 (
    set "RUNTIME_STATUS=ERROR: Failed to download Microsoft VC++ Redistributable x64"
    echo [ERROR] Could not download VC++ Redistributable from %VC_URL%.
    goto :FAIL
)

echo.
echo [CONFIRM] Downloaded VC++ Redistributable to: "%VC_PATH%"
set "RUN_VC_EXEC="
set /p "RUN_VC_EXEC=Install Microsoft Visual C++ 2015-2022 Redistributable (x64) now? [Y/N]: "
if /i "%RUN_VC_EXEC%"=="y" goto :EXEC_VC_INSTALLER
if /i "%RUN_VC_EXEC%"=="yes" goto :EXEC_VC_INSTALLER

set "RUNTIME_STATUS=CANCELLED (VC++ Redistributable declined)"
echo [INFO] Installation declined. Run "%VC_PATH%" manually, then re-run install.bat.
goto :FAIL

:EXEC_VC_INSTALLER
echo [INFO] Installing Microsoft VC++ Redistributable ^(x64^)...
start "" /wait "%VC_PATH%" /install /passive /norestart
del /f /q "%VC_PATH%" >nul 2>&1
if exist "%SystemRoot%\System32\vcruntime140.dll" if exist "%SystemRoot%\System32\vcruntime140_1.dll" set "VC_OK=1"
if not "%VC_OK%"=="1" (
    set "RUNTIME_STATUS=ERROR: VC++ runtime DLLs still missing after install"
    echo [ERROR] VC++ Redistributable installation did not complete or needs a reboot.
    goto :FAIL
)
echo [OK] Microsoft VC++ Redistributable ^(x64^) installed.

:CHECK_WEBVIEW2
set "WV2_OK=0"
reg query "HKLM\SOFTWARE\WOW6432Node\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" /v pv >nul 2>&1 && set "WV2_OK=1"
if "%WV2_OK%"=="0" reg query "HKLM\SOFTWARE\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" /v pv >nul 2>&1 && set "WV2_OK=1"
if "%WV2_OK%"=="0" reg query "HKCU\Software\Microsoft\EdgeUpdate\Clients\{F3017226-FE2A-4295-8BDF-00C3A9A7E4C5}" /v pv >nul 2>&1 && set "WV2_OK=1"

if "%WV2_OK%"=="1" (
    echo [OK] Windows runtimes verified ^(VC++ x64 ^& Microsoft Edge WebView2^).
    set "RUNTIME_STATUS=OK (VC++ x64 and Edge WebView2 available)"
    goto :STEP_VENV
)

echo [!] Microsoft Edge WebView2 Runtime was not found ^(used for the native desktop window^).
set "WV2_URL=https://go.microsoft.com/fwlink/p/?LinkId=2124703"
set "WV2_PATH=%TEMP%\MicrosoftEdgeWebview2Setup.exe"
call :DOWNLOAD_FILE "%WV2_URL%" "%WV2_PATH%"
if errorlevel 1 (
    echo [WARN] Could not download WebView2 bootstrapper. desktop_app.py will fall back to Edge/Chrome app mode.
    set "RUNTIME_STATUS=OK (VC++ x64 verified; WebView2 skipped/fallback)"
    goto :STEP_VENV
)

echo.
set "RUN_WV2_EXEC="
set /p "RUN_WV2_EXEC=Install Microsoft Edge WebView2 Runtime for native desktop window? [Y/N]: "
if /i "%RUN_WV2_EXEC%"=="y" goto :EXEC_WV2_INSTALLER
if /i "%RUN_WV2_EXEC%"=="yes" goto :EXEC_WV2_INSTALLER

echo [WARN] Skipped WebView2 install; desktop_app.py will use standalone browser app fallback.
set "RUNTIME_STATUS=OK (VC++ x64 verified; WebView2 skipped)"
goto :STEP_VENV

:EXEC_WV2_INSTALLER
echo [INFO] Installing Microsoft Edge WebView2 Runtime...
start "" /wait "%WV2_PATH%" /install
del /f /q "%WV2_PATH%" >nul 2>&1
set "RUNTIME_STATUS=OK (VC++ x64 and WebView2 setup complete)"
echo [OK] Windows runtimes setup complete.

rem ----------------------------------------------------------------------------
rem 3. VIRTUAL ENVIRONMENT & PYTHON PACKAGES (requirements.txt)
rem ----------------------------------------------------------------------------
:STEP_VENV
echo.
echo [3/7] Checking virtual environment ^(venv^) and Python packages...

if exist "venv\Scripts\python.exe" goto :VENV_CHECK_EXISTING
echo [INFO] Creating virtual environment in "venv"...
"%SYS_PYTHON%" -m venv venv
if errorlevel 1 (
    set "DEPS_STATUS=ERROR: Failed to create virtual environment (venv)"
    echo [ERROR] Could not create virtual environment in "%CD%\venv".
    goto :FAIL
)
echo [OK] Created virtual environment "venv".
goto :VENV_ACTIVATE

:VENV_CHECK_EXISTING
"%CD%\venv\Scripts\python.exe" -B -c "import sys; v=sys.version_info; sys.exit(0 if (v.major==3 and v.minor>=9) else 1)" >nul 2>&1
if errorlevel 1 (
    set "DEPS_STATUS=ERROR: Existing venv uses incompatible Python"
    echo [ERROR] Existing virtual environment has an unsupported Python version.
    echo         Remove or rename "venv" and re-run install.bat to recreate it cleanly.
    goto :FAIL
)
echo [OK] Existing virtual environment found ^(venv^). Reusing it.

:VENV_ACTIVATE
if not exist "venv\Scripts\activate.bat" (
    set "DEPS_STATUS=ERROR: venv\Scripts\activate.bat missing"
    echo [ERROR] Virtual environment activation script not found.
    goto :FAIL
)
call "%CD%\venv\Scripts\activate.bat"
set "VENV_PY=%CD%\venv\Scripts\python.exe"
echo [OK] Virtual environment activated.

if not exist "requirements.txt" (
    set "DEPS_STATUS=ERROR: requirements.txt not found"
    echo [ERROR] requirements.txt is missing in "%CD%".
    goto :FAIL
)

set "DEPS_SATISFIED=0"
"%VENV_PY%" -B -c "import sys, importlib.metadata as md; from pip._vendor.packaging.requirements import Requirement; from pip._vendor.packaging.version import Version; from pip._vendor.packaging.utils import canonicalize_name; inst={canonicalize_name(d.metadata['Name']): Version(d.version) for d in md.distributions() if d.metadata.get('Name')}; reqs=[Requirement(l.split('#',1)[0].strip()) for l in open('requirements.txt',encoding='utf-8') if l.split('#',1)[0].strip()]; missing=[str(r) for r in reqs if canonicalize_name(r.name) not in inst or not r.specifier.contains(inst[canonicalize_name(r.name)], prereleases=True)]; print('Missing/outdated: ' + ', '.join(missing) if missing else 'All requirements satisfied.'); sys.exit(2 if missing else 0)"
if not errorlevel 1 set "DEPS_SATISFIED=1"

echo [INFO] Checking/upgrading pip inside virtual environment...
"%VENV_PY%" -m pip install --upgrade pip --disable-pip-version-check --timeout 10 --retries 1
if not errorlevel 1 goto :AFTER_PIP_UPGRADE

if "%DEPS_SATISFIED%"=="1" (
    echo [WARN] Could not reach PyPI to upgrade pip ^(offline or network unavailable^). Continuing with existing pip.
    goto :AFTER_PIP_UPGRADE
)
set "DEPS_STATUS=ERROR: Network error while upgrading pip"
echo [ERROR] Failed to upgrade pip. Please verify your internet connection and retry.
goto :FAIL

:AFTER_PIP_UPGRADE
if "%DEPS_SATISFIED%"=="1" (
    echo [SKIP] Dependencies from requirements.txt are already satisfied. Skipping reinstallation.
    set "DEPS_STATUS=OK (already satisfied; skipped reinstallation)"
    goto :VERIFY_IMPORTS
)

echo [INFO] Installing dependencies from requirements.txt...
"%VENV_PY%" -m pip install -r requirements.txt --disable-pip-version-check
if errorlevel 1 (
    set "DEPS_STATUS=ERROR: pip install -r requirements.txt failed"
    echo [ERROR] Package installation failed. Check internet connectivity, disk space, and VC++ runtimes.
    goto :FAIL
)
set "DEPS_STATUS=OK (installed from requirements.txt)"

:VERIFY_IMPORTS
"%VENV_PY%" -B -c "import sys, importlib.metadata as md; from pip._vendor.packaging.requirements import Requirement; from pip._vendor.packaging.version import Version; from pip._vendor.packaging.utils import canonicalize_name; inst={canonicalize_name(d.metadata['Name']): Version(d.version) for d in md.distributions() if d.metadata.get('Name')}; reqs=[Requirement(l.split('#',1)[0].strip()) for l in open('requirements.txt',encoding='utf-8') if l.split('#',1)[0].strip()]; missing=[str(r) for r in reqs if canonicalize_name(r.name) not in inst or not r.specifier.contains(inst[canonicalize_name(r.name)], prereleases=True)]; sys.exit(2 if missing else 0)"
if errorlevel 1 (
    set "DEPS_STATUS=ERROR: Some packages failed post-install verification"
    echo [ERROR] Some requirements in requirements.txt are still missing or incompatible.
    goto :FAIL
)

echo [INFO] Verifying core application modules and packages...
"%VENV_PY%" -B -c "import importlib.util; missing=[m for m in ('torch','torchvision','streamlit','altair','pandas','qdrant_client','pypdf','reportlab','dotenv','tiktoken','webview','llama_index.core','llama_index.llms.ollama','llama_index.embeddings.huggingface','llama_index.vector_stores.qdrant') if importlib.util.find_spec(m) is None]; assert not missing, f'Missing specs: {missing}'; import torch, streamlit, pypdf, reportlab, qdrant_client, dotenv, tiktoken, webview, audit_db, compliance_core, ui_theme, desktop_app"
if errorlevel 1 (
    set "DEPS_STATUS=ERROR: Core module import check failed"
    echo [ERROR] One or more Python/DLL modules failed to import ^(verify VC++ x64 runtime and requirements^).
    goto :FAIL
)
echo [OK] All Python packages and app modules verified.

rem ----------------------------------------------------------------------------
rem 4. ENVIRONMENT SETUP (.env)
rem ----------------------------------------------------------------------------
:STEP_ENV
echo.
echo [4/7] Checking environment configuration ^(.env^)...

if exist ".env" (
    echo [OK] Existing .env found. Preserving all existing configuration.
    set "ENV_STATUS=OK (preserved existing .env)"
    goto :STEP_OLLAMA
)

if not exist ".env.example" (
    set "ENV_STATUS=ERROR: Neither .env nor .env.example exists"
    echo [ERROR] .env and .env.example are both missing.
    goto :FAIL
)

copy /y ".env.example" ".env" >nul
if errorlevel 1 (
    set "ENV_STATUS=ERROR: Failed to copy .env.example to .env"
    echo [ERROR] Could not create .env from .env.example.
    goto :FAIL
)
echo [OK] Created .env from .env.example.
set "ENV_STATUS=OK (created from .env.example)"

rem ----------------------------------------------------------------------------
rem 5. OLLAMA SETUP
rem ----------------------------------------------------------------------------
:STEP_OLLAMA
echo.
echo [5/7] Checking Ollama installation and background service...

set "OLLAMA_CMD="
call :FIND_OLLAMA
if defined OLLAMA_CMD goto :OLLAMA_INSTALLED

echo [!] Ollama was not found on this system.
echo [INFO] Checking free disk space before downloading official Ollama installer...
"%VENV_PY%" -B -c "import pathlib, shutil, sys; cand=pathlib.Path(sys.argv[1]).resolve(); target=next((p for p in [cand]+list(cand.parents) if p.exists()), pathlib.Path.cwd()); free_gb=shutil.disk_usage(str(target)).free/(1024**3); req_gb=float(sys.argv[2]); print(f'Free space at {target}: {free_gb:.2f} GB (recommended >= {req_gb:.1f} GB)'); sys.exit(0 if free_gb>=req_gb else 1)" "%TEMP%" "3.0"
if errorlevel 1 (
    set "OLLAMA_STATUS=ERROR: Insufficient disk space to download/install Ollama"
    echo [ERROR] Insufficient disk space to download and install Ollama ^(at least 3.0 GB free recommended^).
    goto :FAIL
)

set "OLLAMA_INSTALLER_URL=https://ollama.com/download/OllamaSetup.exe"
set "OLLAMA_INSTALLER_PATH=%TEMP%\OllamaSetup.exe"
call :DOWNLOAD_FILE "%OLLAMA_INSTALLER_URL%" "%OLLAMA_INSTALLER_PATH%"
if errorlevel 1 (
    set "OLLAMA_STATUS=ERROR: Failed to download OllamaSetup.exe"
    echo [ERROR] Could not download the official Ollama installer from %OLLAMA_INSTALLER_URL%.
    echo         Check your internet connection or install manually from https://ollama.com/download
    goto :FAIL
)

echo.
echo [CONFIRM] Official installer downloaded to: "%OLLAMA_INSTALLER_PATH%"
set "RUN_OLLAMA_EXEC="
set /p "RUN_OLLAMA_EXEC=Do you want to run OllamaSetup.exe now? [Y/N]: "
if /i "%RUN_OLLAMA_EXEC%"=="y" goto :EXEC_OLLAMA_INSTALLER
if /i "%RUN_OLLAMA_EXEC%"=="yes" goto :EXEC_OLLAMA_INSTALLER

set "OLLAMA_STATUS=CANCELLED (installer downloaded; execution declined)"
echo [INFO] Ollama installer execution was declined.
echo        You can run "%OLLAMA_INSTALLER_PATH%" manually later, then re-run install.bat.
goto :FAIL

:EXEC_OLLAMA_INSTALLER
echo [INFO] Launching official Ollama installer... Please complete the setup wizard.
start "" /wait "%OLLAMA_INSTALLER_PATH%"
del /f /q "%OLLAMA_INSTALLER_PATH%" >nul 2>&1

call :FIND_OLLAMA
if not defined OLLAMA_CMD (
    set "OLLAMA_STATUS=ERROR: Ollama executable still not found after installation"
    echo [ERROR] Ollama installer finished, but ollama.exe could not be located.
    echo         If you just updated PATH, open a new terminal and re-run install.bat.
    goto :FAIL
)

:OLLAMA_INSTALLED
echo [OK] Ollama executable found: "%OLLAMA_CMD%"

"%VENV_PY%" -B -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=2.0)" >nul 2>&1
if not errorlevel 1 (
    echo [OK] Ollama background service is already running.
    set "OLLAMA_STATUS=OK (installed and active)"
    goto :STEP_MODELS
)

echo [INFO] Ollama service is not running. Starting "ollama serve" in background...
"%VENV_PY%" -B -c "import subprocess, sys; flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'DETACHED_PROCESS',0)|getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0); subprocess.Popen([sys.argv[1],'serve'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)" "%OLLAMA_CMD%"

set "OLLAMA_UP=0"
for /L %%W in (1,1,15) do call :WAIT_OLLAMA_STEP

if not "%OLLAMA_UP%"=="1" (
    set "OLLAMA_STATUS=ERROR: Ollama installed but service did not respond on port 11434"
    echo [ERROR] Ollama service failed to start on http://127.0.0.1:11434.
    echo         Try starting the Ollama desktop app or running "ollama serve" manually.
    goto :FAIL
)

echo [OK] Ollama service started and reachable on http://127.0.0.1:11434.
set "OLLAMA_STATUS=OK (installed and started)"

rem ----------------------------------------------------------------------------
rem 6. LOCAL AI MODELS & OFFLINE CACHES (qwen3:8b, BGE-small, tiktoken)
rem ----------------------------------------------------------------------------
:STEP_MODELS
echo.
echo [6/7] Checking local AI models and offline tokenizer caches...

set "TARGET_LLM=qwen3:8b"
set "TARGET_EMBED=BAAI/bge-small-en-v1.5"
set "CFG_TMP=%TEMP%\acm_model_cfg.txt"
if exist "%CFG_TMP%" del /f /q "%CFG_TMP%" >nul 2>&1
"%VENV_PY%" -B -c "import sys; from dotenv import dotenv_values; c=dotenv_values('.env'); open(sys.argv[1],'w',encoding='utf-8').write((c.get('OLLAMA_MODEL') or 'qwen3:8b').strip() + '\n' + (c.get('EMBEDDING_MODEL') or 'BAAI/bge-small-en-v1.5').strip())" "%CFG_TMP%" >nul 2>&1
if exist "%CFG_TMP%" (
    for /f "usebackq tokens=1* delims=:" %%A in (`findstr /n "^" "%CFG_TMP%"`) do (
        if "%%A"=="1" if not "%%B"=="" set "TARGET_LLM=%%B"
        if "%%A"=="2" if not "%%B"=="" set "TARGET_EMBED=%%B"
    )
    del /f /q "%CFG_TMP%" >nul 2>&1
)

"%VENV_PY%" -B -c "import json, sys, urllib.request; target=sys.argv[1].lower(); data=json.loads(urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=3.0).read().decode('utf-8')); names=[str(m.get('name','')).lower() for m in data.get('models',[])]; sys.exit(0 if (target in names or target+':latest' in names) else 2)" "%TARGET_LLM%" >nul 2>&1
if not errorlevel 1 (
    echo [SKIP] Model "%TARGET_LLM%" is already available in Ollama. Skipping download.
    set "QWEN_STATUS=OK (already available: %TARGET_LLM%)"
    goto :STEP_EMBED
)

echo [!] Model "%TARGET_LLM%" was not found locally. Checking disk space...
set "OLLAMA_DISK_TARGET=%USERPROFILE%\.ollama"
if defined OLLAMA_MODELS set "OLLAMA_DISK_TARGET=%OLLAMA_MODELS%"
"%VENV_PY%" -B -c "import pathlib, shutil, sys; cand=pathlib.Path(sys.argv[1]).resolve(); target=next((p for p in [cand]+list(cand.parents) if p.exists()), pathlib.Path.cwd()); free_gb=shutil.disk_usage(str(target)).free/(1024**3); req_gb=float(sys.argv[2]); print(f'Free space at {target}: {free_gb:.2f} GB (required >= {req_gb:.1f} GB)'); sys.exit(0 if free_gb>=req_gb else 1)" "%OLLAMA_DISK_TARGET%" "6.5"
if errorlevel 1 (
    set "QWEN_STATUS=ERROR: Insufficient disk space for %TARGET_LLM% (~5.2 GB + temp buffer)"
    echo [ERROR] Insufficient disk space to download %TARGET_LLM% ^(need at least 6.5 GB free^).
    goto :FAIL
)

echo [INFO] Pulling %TARGET_LLM% automatically via Ollama ^(progress shown below^)...
"%OLLAMA_CMD%" pull "%TARGET_LLM%"
if not errorlevel 1 goto :QWEN_VERIFY

"%VENV_PY%" -B -c "import pathlib, shutil, sys; cand=pathlib.Path(sys.argv[1]).resolve(); target=next((p for p in [cand]+list(cand.parents) if p.exists()), pathlib.Path.cwd()); sys.exit(0 if shutil.disk_usage(str(target)).free/(1024**3)>=1.0 else 1)" "%OLLAMA_DISK_TARGET%" >nul 2>&1
if errorlevel 1 (
    set "QWEN_STATUS=ERROR: Insufficient disk space while pulling %TARGET_LLM%"
    echo [ERROR] Model download failed because disk space ran low during download.
) else (
    set "QWEN_STATUS=ERROR: Network or Ollama registry failure pulling %TARGET_LLM%"
    echo [ERROR] Failed to pull %TARGET_LLM%. Check your internet connection and Ollama service, then retry.
)
goto :FAIL

:QWEN_VERIFY
"%VENV_PY%" -B -c "import json, sys, urllib.request; target=sys.argv[1].lower(); data=json.loads(urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=3.0).read().decode('utf-8')); names=[str(m.get('name','')).lower() for m in data.get('models',[])]; sys.exit(0 if (target in names or target+':latest' in names) else 1)" "%TARGET_LLM%" >nul 2>&1
if errorlevel 1 (
    set "QWEN_STATUS=ERROR: %TARGET_LLM% did not verify after pull"
    echo [ERROR] Download completed, but %TARGET_LLM% was not found in Ollama's local model list.
    goto :FAIL
)
echo [OK] Model "%TARGET_LLM%" downloaded and verified successfully.
set "QWEN_STATUS=OK (downloaded and verified: %TARGET_LLM%)"

:STEP_EMBED
"%VENV_PY%" -B -c "import os, pathlib, sys; repo='models--' + sys.argv[1].replace('/','--'); roots=[p for p in [os.path.join(os.environ.get('HF_HOME',''),'hub') if os.environ.get('HF_HOME') else '', os.environ.get('HUGGINGFACE_HUB_CACHE',''), os.environ.get('HF_HUB_CACHE',''), os.path.expanduser('~/.cache/huggingface/hub'), os.path.join(os.environ.get('LOCALAPPDATA',''),'llama_index','llama_index','Cache')] if p]; hits=[str(w) for r in roots for w in pathlib.Path(r,repo,'snapshots').glob('*/*') if w.name in ('model.safetensors','pytorch_model.bin') and w.stat().st_size>10000000 and (w.parent/'config.json').exists()]; print('Found cached weights: ' + hits[0] if hits else 'Not found in local HuggingFace/LlamaIndex cache.'); sys.exit(0 if hits else 2)" "%TARGET_EMBED%"
if errorlevel 1 goto :EMBED_INIT_ONLINE

echo [INFO] Verifying offline loading of cached %TARGET_EMBED%...
set "ORIG_HF_OFFLINE=%HF_HUB_OFFLINE%"
set "ORIG_TF_OFFLINE=%TRANSFORMERS_OFFLINE%"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
"%VENV_PY%" -B -c "import sys, compliance_core; _, dim, err = compliance_core.load_embedding_model_uncached(sys.argv[1]); print(f'OK: {sys.argv[1]} ({dim}-dim) loaded offline.' if not err else f'Cache verification warning: {err}'); sys.exit(0 if not err else 1)" "%TARGET_EMBED%"
set "EMBED_OFFLINE_ERR=%ERRORLEVEL%"
set "HF_HUB_OFFLINE=%ORIG_HF_OFFLINE%"
set "TRANSFORMERS_OFFLINE=%ORIG_TF_OFFLINE%"
if "%EMBED_OFFLINE_ERR%"=="0" (
    set "EMBED_STATUS=OK (already cached locally and verified; skipped download)"
    goto :STEP_TOKENIZER
)
echo [WARN] Existing cache check did not pass offline verification. Repairing via online initialization...

:EMBED_INIT_ONLINE
echo [INFO] Downloading/initializing %TARGET_EMBED% via project embedding engine ^(~133 MB^)...
"%VENV_PY%" -B -c "import pathlib, shutil, sys; cand=pathlib.Path(sys.argv[1]).resolve(); target=next((p for p in [cand]+list(cand.parents) if p.exists()), pathlib.Path.cwd()); free_gb=shutil.disk_usage(str(target)).free/(1024**3); req_gb=float(sys.argv[2]); sys.exit(0 if free_gb>=req_gb else 1)" "%LOCALAPPDATA%" "0.5" >nul 2>&1
if errorlevel 1 (
    set "EMBED_STATUS=ERROR: Insufficient disk space for %TARGET_EMBED% (~0.5 GB required)"
    echo [ERROR] Insufficient disk space to cache %TARGET_EMBED%.
    goto :FAIL
)

set "ORIG_HF_OFFLINE=%HF_HUB_OFFLINE%"
set "ORIG_TF_OFFLINE=%TRANSFORMERS_OFFLINE%"
set "HF_HUB_OFFLINE="
set "TRANSFORMERS_OFFLINE="
"%VENV_PY%" -B -c "import sys, compliance_core; _, dim, err = compliance_core.load_embedding_model_uncached(sys.argv[1]); print(f'OK: {sys.argv[1]} ({dim}-dim) cached and verified.' if not err else f'ERROR: {err}'); sys.exit(0 if not err else 1)" "%TARGET_EMBED%"
set "EMBED_ONLINE_ERR=%ERRORLEVEL%"
set "HF_HUB_OFFLINE=%ORIG_HF_OFFLINE%"
set "TRANSFORMERS_OFFLINE=%ORIG_TF_OFFLINE%"
if not "%EMBED_ONLINE_ERR%"=="0" (
    set "EMBED_STATUS=ERROR: Failed to initialize %TARGET_EMBED%"
    echo [ERROR] Could not download or initialize %TARGET_EMBED%. Check internet access and retry.
    goto :FAIL
)
set "EMBED_STATUS=OK (downloaded/cached and verified: %TARGET_EMBED%)"

:STEP_TOKENIZER
echo [INFO] Checking/caching LlamaIndex chunker tokenizer ^(tiktoken cl100k_base^)...
"%VENV_PY%" -B -c "import tiktoken; from llama_index.core.node_parser import SentenceSplitter; enc=tiktoken.get_encoding('cl100k_base'); sp=SentenceSplitter(chunk_size=512, chunk_overlap=64); assert len(enc.encode('offline tokenizer ready'))>=1 and len(sp.split_text('Policy test. '*10))>=1; print('OK: tiktoken cl100k_base and SentenceSplitter verified locally.')"
if errorlevel 1 (
    set "TOKENIZER_STATUS=ERROR: Failed to cache/verify tiktoken cl100k_base"
    echo [ERROR] Could not cache tiktoken cl100k_base needed by SentenceSplitter offline.
    goto :FAIL
)
set "TOKENIZER_STATUS=OK (tiktoken cl100k_base cached and verified)"

rem ----------------------------------------------------------------------------
rem 7. DATABASE & DIRECTORY SETUP
rem ----------------------------------------------------------------------------
:STEP_DB
echo.
echo [7/7] Initializing directories, Qdrant database, and SQLite audit history...

set "DB_STATUS_FILE=%TEMP%\acm_db_init_status.txt"
if exist "%DB_STATUS_FILE%" del /f /q "%DB_STATUS_FILE%" >nul 2>&1
"%VENV_PY%" -B -c "import os, sqlite3, sys, qdrant_client, audit_db, compliance_core; from dotenv import dotenv_values; from qdrant_client.http import models as rest_models; cfg=dotenv_values('.env'); q_path=cfg.get('QDRANT_PATH') or compliance_core.DEFAULT_QDRANT_DB_PATH; coll=cfg.get('QDRANT_COLLECTION') or compliance_core.DEFAULT_COLLECTION_NAME; os.makedirs(compliance_core.DEFAULT_POLICIES_DIR, exist_ok=True); os.makedirs(q_path, exist_ok=True); audit_db.init_audit_db(audit_db.DEFAULT_DB_PATH); conn=sqlite3.connect(audit_db.DEFAULT_DB_PATH); db_rows=conn.execute('SELECT COUNT(*) FROM audit_history').fetchone()[0]; conn.close(); client=qdrant_client.QdrantClient(path=q_path); exists=coll in [c.name for c in client.get_collections().collections]; _=(None if exists else client.create_collection(collection_name=coll, vectors_config=rest_models.VectorParams(size=384, distance=rest_models.Distance.COSINE))); pts, dim=compliance_core.probe_qdrant_status(client, coll); client.close(); pol_cnt=len(os.listdir(compliance_core.DEFAULT_POLICIES_DIR)); q_state='preserved existing' if exists else 'initialized empty'; open(sys.argv[1],'w',encoding='utf-8').write(f'OK ({q_state} Qdrant {coll}: {pts} vectors, dim={dim}; SQLite: {db_rows} audit rows; policies/: {pol_cnt} files)')" "%DB_STATUS_FILE%"
if errorlevel 1 (
    if exist "%DB_STATUS_FILE%" del /f /q "%DB_STATUS_FILE%" >nul 2>&1
    set "DB_STATUS=ERROR: Database/directory initialization failed"
    echo [ERROR] Failed to initialize Qdrant or SQLite databases ^(close any running app holding qdrant_db lock and retry^).
    goto :FAIL
)
set /p DB_STATUS=<"%DB_STATUS_FILE%"
if exist "%DB_STATUS_FILE%" del /f /q "%DB_STATUS_FILE%" >nul 2>&1
echo [%DB_STATUS%]

rem ----------------------------------------------------------------------------
rem 8. COMPLETION SUMMARY
rem ----------------------------------------------------------------------------
echo.
echo ============================================================================
echo   SETUP SUMMARY
echo ============================================================================
echo   Python Setup       : %PYTHON_STATUS%
echo   Windows Runtimes   : %RUNTIME_STATUS%
echo   Python Packages    : %DEPS_STATUS%
echo   Environment ^(.env^) : %ENV_STATUS%
echo   Ollama Service     : %OLLAMA_STATUS%
echo   Local LLM Model    : %QWEN_STATUS%
echo   Embedding Model    : %EMBED_STATUS%
echo   Offline Tokenizer  : %TOKENIZER_STATUS%
echo   Databases ^& Paths  : %DB_STATUS%
echo ============================================================================
echo.
echo [SUCCESS] AI Compliance ^& Policy Drift Monitor setup completed successfully!
echo           Double-click start_app.bat ^(or run .\start_app.bat^) to launch.
echo.
if not "%NO_PAUSE%"=="1" pause
endlocal
exit /b 0

:FAIL
echo.
echo ============================================================================
echo   SETUP SUMMARY ^(INCOMPLETE^)
echo ============================================================================
echo   Python Setup       : %PYTHON_STATUS%
echo   Windows Runtimes   : %RUNTIME_STATUS%
echo   Python Packages    : %DEPS_STATUS%
echo   Environment ^(.env^) : %ENV_STATUS%
echo   Ollama Service     : %OLLAMA_STATUS%
echo   Local LLM Model    : %QWEN_STATUS%
echo   Embedding Model    : %EMBED_STATUS%
echo   Offline Tokenizer  : %TOKENIZER_STATUS%
echo   Databases ^& Paths  : %DB_STATUS%
echo ============================================================================
echo.
echo [ERROR] Setup failed or was cancelled. Please address the issue above and
echo         re-run install.bat.
echo.
if not "%NO_PAUSE%"=="1" pause
endlocal
exit /b 1

:DOWNLOAD_FILE
set "DL_URL=%~1"
set "DL_OUT=%~2"
if exist "%DL_OUT%" del /f /q "%DL_OUT%" >nul 2>&1
echo [INFO] Downloading from: %DL_URL%
where curl.exe >nul 2>&1
if errorlevel 1 goto :DOWNLOAD_VIA_PS
curl.exe -fL --progress-bar --connect-timeout 20 -o "%DL_OUT%" "%DL_URL%"
if not errorlevel 1 goto :DOWNLOAD_VERIFY
:DOWNLOAD_VIA_PS
echo [INFO] Retrying download via PowerShell...
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri '%DL_URL%' -OutFile '%DL_OUT%'"
:DOWNLOAD_VERIFY
if not exist "%DL_OUT%" exit /b 1
for %%F in ("%DL_OUT%") do set "DL_SIZE=%%~zF"
if "%DL_SIZE%"=="0" (
    del /f /q "%DL_OUT%" >nul 2>&1
    exit /b 1
)
exit /b 0

:FIND_PYTHON
set "SYS_PYTHON="
set "PY_VER="
for /f "usebackq delims=" %%I in (`py -3 -B -c "import sys; v=sys.version_info; print(sys.executable) if (v.major==3 and v.minor>=9) else None" 2^>nul`) do (
    if not defined SYS_PYTHON set "SYS_PYTHON=%%I"
)
if not defined SYS_PYTHON (
    for /f "usebackq delims=" %%I in (`python -B -c "import sys; v=sys.version_info; print(sys.executable) if (v.major==3 and v.minor>=9) else None" 2^>nul`) do (
        if not defined SYS_PYTHON set "SYS_PYTHON=%%I"
    )
)
if not defined SYS_PYTHON (
    for %%P in (
        "%LOCALAPPDATA%\Programs\Python\Python311\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
        "%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
        "%ProgramFiles%\Python311\python.exe"
        "%ProgramFiles%\Python312\python.exe"
    ) do (
        if not defined SYS_PYTHON if exist "%%~P" (
            "%%~P" -B -c "import sys; v=sys.version_info; sys.exit(0 if (v.major==3 and v.minor>=9) else 1)" >nul 2>&1
            if not errorlevel 1 set "SYS_PYTHON=%%~P"
        )
    )
)
if not defined SYS_PYTHON exit /b 1
set "PY_VER_FILE=%TEMP%\acm_py_ver.txt"
if exist "%PY_VER_FILE%" del /f /q "%PY_VER_FILE%" >nul 2>&1
"%SYS_PYTHON%" -B -c "import sys; v=sys.version_info; open(sys.argv[1],'w',encoding='utf-8').write(f'{v.major}.{v.minor}.{v.micro}')" "%PY_VER_FILE%" >nul 2>&1
if exist "%PY_VER_FILE%" (
    set /p PY_VER=<"%PY_VER_FILE%"
    del /f /q "%PY_VER_FILE%" >nul 2>&1
)
exit /b 0

:FIND_OLLAMA
set "OLLAMA_CMD="
for /f "usebackq delims=" %%O in (`where ollama 2^>nul`) do (
    if not defined OLLAMA_CMD set "OLLAMA_CMD=%%O"
)
if not defined OLLAMA_CMD (
    if exist "%LOCALAPPDATA%\Programs\Ollama\ollama.exe" set "OLLAMA_CMD=%LOCALAPPDATA%\Programs\Ollama\ollama.exe"
)
if not defined OLLAMA_CMD (
    if exist "%ProgramFiles%\Ollama\ollama.exe" set "OLLAMA_CMD=%ProgramFiles%\Ollama\ollama.exe"
)
exit /b 0

:WAIT_OLLAMA_STEP
if "%OLLAMA_UP%"=="1" exit /b 0
"%VENV_PY%" -B -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=1.0)" >nul 2>&1
if not errorlevel 1 (
    set "OLLAMA_UP=1"
    exit /b 0
)
timeout /t 1 /nobreak >nul 2>&1
exit /b 0
