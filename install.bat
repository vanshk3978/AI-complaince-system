@echo off
setlocal EnableExtensions

rem ============================================================================
rem AI Compliance & Policy Drift Monitor - Automated First-Time Setup Installer
rem Preserves existing .env, start_app.bat, policies, Qdrant vectors, and DB.
rem ============================================================================

cd /d "%~dp0"
set "PYTHONDONTWRITEBYTECODE=1"

set "NO_PAUSE=0"
if /i "%~1"=="--no-pause" set "NO_PAUSE=1"

set "PYTHON_STATUS=PENDING"
set "DEPS_STATUS=PENDING"
set "ENV_STATUS=PENDING"
set "OLLAMA_STATUS=PENDING"
set "QWEN_STATUS=PENDING"
set "EMBED_STATUS=PENDING"
set "DB_STATUS=PENDING"

echo.
echo ============================================================================
echo   AI Compliance ^& Policy Drift Monitor - Automated Installer
echo ============================================================================
echo   Workspace: "%CD%"
echo.

rem ----------------------------------------------------------------------------
rem 1. PYTHON & VIRTUAL ENVIRONMENT SETUP
rem ----------------------------------------------------------------------------
echo [1/6] Checking Python installation and virtual environment...

set "SYS_PYTHON="
set "PY_VER="

for /f "usebackq delims=" %%I in (`py -3 -B -c "import sys; print(sys.executable)" 2^>nul`) do (
    if not defined SYS_PYTHON set "SYS_PYTHON=%%I"
)

if not defined SYS_PYTHON (
    for /f "usebackq delims=" %%I in (`python -B -c "import sys; print(sys.executable)" 2^>nul`) do (
        if not defined SYS_PYTHON set "SYS_PYTHON=%%I"
    )
)

if not defined SYS_PYTHON (
    set "PYTHON_STATUS=ERROR: Python 3.9+ is not installed or not on PATH"
    echo [ERROR] Python 3.9 or higher was not found on this computer.
    echo         Please install official Python 3.11+ for Windows from:
    echo         https://www.python.org/downloads/windows/
    echo         Make sure to check "Add python.exe to PATH" during installation.
    goto :FAIL
)

set "PY_VER_FILE=%TEMP%\acm_py_ver.txt"
if exist "%PY_VER_FILE%" del /f /q "%PY_VER_FILE%" >nul 2>&1
"%SYS_PYTHON%" -B -c "import sys; v=sys.version_info; open(sys.argv[1],'w',encoding='utf-8').write(f'{v.major}.{v.minor}.{v.micro}')" "%PY_VER_FILE%" >nul 2>&1
if exist "%PY_VER_FILE%" (
    set /p PY_VER=<"%PY_VER_FILE%"
    del /f /q "%PY_VER_FILE%" >nul 2>&1
)

"%SYS_PYTHON%" -B -c "import sys; v=sys.version_info; sys.exit(0 if (v.major==3 and v.minor>=9) else 1)" >nul 2>&1
if errorlevel 1 (
    set "PYTHON_STATUS=ERROR: Incompatible Python %PY_VER% (requires Python 3.9+)"
    echo [ERROR] Detected Python %PY_VER% at "%SYS_PYTHON%".
    echo         This project requires Python 3.9 or newer ^(recommended: 3.10 - 3.12^).
    echo         Download official Python from https://www.python.org/downloads/windows/
    goto :FAIL
)

set "PYTHON_STATUS=OK (Python %PY_VER%)"
echo [OK] Compatible Python detected: %PY_VER%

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
    goto :STEP_ENV
)

echo [INFO] Installing dependencies from requirements.txt...
"%VENV_PY%" -m pip install -r requirements.txt --disable-pip-version-check
if errorlevel 1 (
    set "DEPS_STATUS=ERROR: pip install -r requirements.txt failed"
    echo [ERROR] Package installation failed. Check internet connectivity, disk space, and Python build tools.
    goto :FAIL
)

"%VENV_PY%" -B -c "import sys, importlib.metadata as md; from pip._vendor.packaging.requirements import Requirement; from pip._vendor.packaging.version import Version; from pip._vendor.packaging.utils import canonicalize_name; inst={canonicalize_name(d.metadata['Name']): Version(d.version) for d in md.distributions() if d.metadata.get('Name')}; reqs=[Requirement(l.split('#',1)[0].strip()) for l in open('requirements.txt',encoding='utf-8') if l.split('#',1)[0].strip()]; missing=[str(r) for r in reqs if canonicalize_name(r.name) not in inst or not r.specifier.contains(inst[canonicalize_name(r.name)], prereleases=True)]; sys.exit(2 if missing else 0)"
if errorlevel 1 (
    set "DEPS_STATUS=ERROR: Some packages failed post-install verification"
    echo [ERROR] Some requirements in requirements.txt are still missing or incompatible after installation.
    goto :FAIL
)
set "DEPS_STATUS=OK (installed from requirements.txt)"
echo [OK] All dependencies installed cleanly.

rem ----------------------------------------------------------------------------
rem 2. ENVIRONMENT SETUP (.env)
rem ----------------------------------------------------------------------------
:STEP_ENV
echo.
echo [2/6] Checking environment configuration (.env)...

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
rem 3. OLLAMA SETUP
rem ----------------------------------------------------------------------------
:STEP_OLLAMA
echo.
echo [3/6] Checking Ollama installation and background service...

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
if exist "%OLLAMA_INSTALLER_PATH%" del /f /q "%OLLAMA_INSTALLER_PATH%" >nul 2>&1
echo [INFO] Downloading official Windows installer from:
echo        %OLLAMA_INSTALLER_URL%

where curl.exe >nul 2>&1
if errorlevel 1 goto :DOWNLOAD_OLLAMA_PS
curl.exe -fL --progress-bar --connect-timeout 20 -o "%OLLAMA_INSTALLER_PATH%" "%OLLAMA_INSTALLER_URL%"
if not errorlevel 1 goto :VERIFY_OLLAMA_INSTALLER

:DOWNLOAD_OLLAMA_PS
echo [INFO] Retrying installer download via PowerShell...
powershell -NoProfile -ExecutionPolicy Bypass -Command "[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; Invoke-WebRequest -Uri '%OLLAMA_INSTALLER_URL%' -OutFile '%OLLAMA_INSTALLER_PATH%'"

:VERIFY_OLLAMA_INSTALLER
if not exist "%OLLAMA_INSTALLER_PATH%" (
    set "OLLAMA_STATUS=ERROR: Failed to download OllamaSetup.exe"
    echo [ERROR] Could not download the official Ollama installer from %OLLAMA_INSTALLER_URL%.
    echo         Check your internet connection or install manually from https://ollama.com/download
    goto :FAIL
)

for %%F in ("%OLLAMA_INSTALLER_PATH%") do set "INSTALLER_SIZE=%%~zF"
if "%INSTALLER_SIZE%"=="0" (
    del /f /q "%OLLAMA_INSTALLER_PATH%" >nul 2>&1
    set "OLLAMA_STATUS=ERROR: Downloaded OllamaSetup.exe was empty"
    echo [ERROR] Downloaded installer is empty ^(0 bytes^). Check network/proxy and retry.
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
    goto :STEP_QWEN
)

echo [INFO] Ollama service is not running. Starting "ollama serve" in background...
"%VENV_PY%" -B -c "import subprocess, sys; flags=getattr(subprocess,'CREATE_NO_WINDOW',0)|getattr(subprocess,'DETACHED_PROCESS',0)|getattr(subprocess,'CREATE_NEW_PROCESS_GROUP',0); subprocess.Popen([sys.argv[1],'serve'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)" "%OLLAMA_CMD%"

set "OLLAMA_UP=0"
for /L %%W in (1,1,15) do call :WAIT_OLLAMA_STEP

:OLLAMA_STARTED_CHECK
if not "%OLLAMA_UP%"=="1" (
    set "OLLAMA_STATUS=ERROR: Ollama installed but service did not respond on port 11434"
    echo [ERROR] Ollama service failed to start on http://127.0.0.1:11434.
    echo         Try starting the Ollama desktop app or running "ollama serve" manually.
    goto :FAIL
)

echo [OK] Ollama service started and reachable on http://127.0.0.1:11434.
set "OLLAMA_STATUS=OK (installed and started)"

rem ----------------------------------------------------------------------------
rem 4. AI MODEL SETUP (qwen3:8b)
rem ----------------------------------------------------------------------------
:STEP_QWEN
echo.
echo [4/6] Checking local LLM model (qwen3:8b)...

"%VENV_PY%" -B -c "import json, sys, urllib.request; data=json.loads(urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=3.0).read().decode('utf-8')); names=[m.get('name','') for m in data.get('models',[])]; sys.exit(0 if 'qwen3:8b' in names else 2)" >nul 2>&1
if not errorlevel 1 (
    echo [SKIP] Model "qwen3:8b" is already available in Ollama. Skipping download.
    set "QWEN_STATUS=OK (already available: qwen3:8b)"
    goto :STEP_EMBED
)

echo [!] Model "qwen3:8b" was not found locally.
set "OLLAMA_DISK_TARGET=%USERPROFILE%\.ollama"
if defined OLLAMA_MODELS set "OLLAMA_DISK_TARGET=%OLLAMA_MODELS%"
"%VENV_PY%" -B -c "import pathlib, shutil, sys; cand=pathlib.Path(sys.argv[1]).resolve(); target=next((p for p in [cand]+list(cand.parents) if p.exists()), pathlib.Path.cwd()); free_gb=shutil.disk_usage(str(target)).free/(1024**3); req_gb=float(sys.argv[2]); print(f'Free space at {target}: {free_gb:.2f} GB (required >= {req_gb:.1f} GB)'); sys.exit(0 if free_gb>=req_gb else 1)" "%OLLAMA_DISK_TARGET%" "6.5"
if errorlevel 1 (
    set "QWEN_STATUS=ERROR: Insufficient disk space for qwen3:8b (~5.2 GB + temp buffer)"
    echo [ERROR] Insufficient disk space to download qwen3:8b ^(need at least 6.5 GB free^).
    goto :FAIL
)

echo.
set "PULL_QWEN="
set /p "PULL_QWEN=Model qwen3:8b (~5.2 GB) is missing. Download it now via Ollama? [Y/N]: "
if /i "%PULL_QWEN%"=="y" goto :PULL_QWEN_EXEC
if /i "%PULL_QWEN%"=="yes" goto :PULL_QWEN_EXEC

set "QWEN_STATUS=CANCELLED (qwen3:8b download declined by user)"
echo [INFO] Download of qwen3:8b cancelled. Run "ollama pull qwen3:8b" or re-run install.bat later.
goto :FAIL

:PULL_QWEN_EXEC
echo [INFO] Pulling qwen3:8b ^(progress will be shown below^)...
"%OLLAMA_CMD%" pull qwen3:8b
if not errorlevel 1 goto :QWEN_VERIFY

"%VENV_PY%" -B -c "import pathlib, shutil, sys; cand=pathlib.Path(sys.argv[1]).resolve(); target=next((p for p in [cand]+list(cand.parents) if p.exists()), pathlib.Path.cwd()); sys.exit(0 if shutil.disk_usage(str(target)).free/(1024**3)>=1.0 else 1)" "%OLLAMA_DISK_TARGET%" >nul 2>&1
if errorlevel 1 (
    set "QWEN_STATUS=ERROR: Insufficient disk space while pulling qwen3:8b"
    echo [ERROR] Model download failed because disk space ran low during download.
) else (
    set "QWEN_STATUS=ERROR: Network or Ollama registry failure pulling qwen3:8b"
    echo [ERROR] Failed to pull qwen3:8b. Check your internet connection and Ollama service, then retry.
)
goto :FAIL

:QWEN_VERIFY
"%VENV_PY%" -B -c "import json, sys, urllib.request; data=json.loads(urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=3.0).read().decode('utf-8')); names=[m.get('name','') for m in data.get('models',[])]; sys.exit(0 if 'qwen3:8b' in names else 1)" >nul 2>&1
if errorlevel 1 (
    set "QWEN_STATUS=ERROR: qwen3:8b did not verify after pull"
    echo [ERROR] Download completed, but qwen3:8b was not found in Ollama's local model list.
    goto :FAIL
)

echo [OK] Model "qwen3:8b" downloaded and verified successfully.
set "QWEN_STATUS=OK (downloaded and verified: qwen3:8b)"

rem ----------------------------------------------------------------------------
rem 5. EMBEDDING MODEL SETUP (BAAI/bge-small-en-v1.5)
rem ----------------------------------------------------------------------------
:STEP_EMBED
echo.
echo [5/6] Checking local embedding model (BAAI/bge-small-en-v1.5)...

"%VENV_PY%" -B -c "import os, pathlib, sys; roots=[p for p in [os.path.join(os.environ.get('HF_HOME',''),'hub') if os.environ.get('HF_HOME') else '', os.environ.get('HUGGINGFACE_HUB_CACHE',''), os.environ.get('HF_HUB_CACHE',''), os.path.expanduser('~/.cache/huggingface/hub'), os.path.join(os.environ.get('LOCALAPPDATA',''),'llama_index','llama_index','Cache')] if p]; hits=[str(w) for r in roots for w in pathlib.Path(r,'models--BAAI--bge-small-en-v1.5','snapshots').glob('*/*') if w.name in ('model.safetensors','pytorch_model.bin') and w.stat().st_size>10000000 and (w.parent/'config.json').exists()]; print('Found cached weights: ' + hits[0] if hits else 'Not found in local HuggingFace/LlamaIndex cache.'); sys.exit(0 if hits else 2)"
if errorlevel 1 goto :EMBED_INIT_ONLINE

echo [INFO] Verifying offline loading of cached BAAI/bge-small-en-v1.5...
set "ORIG_HF_OFFLINE=%HF_HUB_OFFLINE%"
set "ORIG_TF_OFFLINE=%TRANSFORMERS_OFFLINE%"
set "HF_HUB_OFFLINE=1"
set "TRANSFORMERS_OFFLINE=1"
"%VENV_PY%" -B -c "import sys, compliance_core; _, dim, err = compliance_core.load_embedding_model_uncached('BAAI/bge-small-en-v1.5'); print(f'OK: BAAI/bge-small-en-v1.5 ({dim}-dim) loaded offline.' if not err else f'Cache verification warning: {err}'); sys.exit(0 if not err else 1)"
set "EMBED_OFFLINE_ERR=%ERRORLEVEL%"
set "HF_HUB_OFFLINE=%ORIG_HF_OFFLINE%"
set "TRANSFORMERS_OFFLINE=%ORIG_TF_OFFLINE%"
if "%EMBED_OFFLINE_ERR%"=="0" (
    set "EMBED_STATUS=OK (already cached locally and verified; skipped download)"
    goto :STEP_DB
)
echo [WARN] Existing cache check did not pass offline verification. Repairing via online initialization...

:EMBED_INIT_ONLINE
echo [INFO] Downloading/initializing BAAI/bge-small-en-v1.5 via project embedding engine (~133 MB)...
"%VENV_PY%" -B -c "import pathlib, shutil, sys; cand=pathlib.Path(sys.argv[1]).resolve(); target=next((p for p in [cand]+list(cand.parents) if p.exists()), pathlib.Path.cwd()); free_gb=shutil.disk_usage(str(target)).free/(1024**3); req_gb=float(sys.argv[2]); sys.exit(0 if free_gb>=req_gb else 1)" "%LOCALAPPDATA%" "0.5" >nul 2>&1
if errorlevel 1 (
    set "EMBED_STATUS=ERROR: Insufficient disk space for BAAI/bge-small-en-v1.5 (~0.5 GB required)"
    echo [ERROR] Insufficient disk space to cache BAAI/bge-small-en-v1.5.
    goto :FAIL
)

set "ORIG_HF_OFFLINE=%HF_HUB_OFFLINE%"
set "ORIG_TF_OFFLINE=%TRANSFORMERS_OFFLINE%"
set "HF_HUB_OFFLINE="
set "TRANSFORMERS_OFFLINE="
"%VENV_PY%" -B -c "import sys, compliance_core; _, dim, err = compliance_core.load_embedding_model_uncached('BAAI/bge-small-en-v1.5'); print(f'OK: BAAI/bge-small-en-v1.5 ({dim}-dim) cached and verified.' if not err else f'ERROR: {err}'); sys.exit(0 if not err else 1)"
set "EMBED_ONLINE_ERR=%ERRORLEVEL%"
set "HF_HUB_OFFLINE=%ORIG_HF_OFFLINE%"
set "TRANSFORMERS_OFFLINE=%ORIG_TF_OFFLINE%"
if not "%EMBED_ONLINE_ERR%"=="0" (
    set "EMBED_STATUS=ERROR: Failed to initialize BAAI/bge-small-en-v1.5"
    echo [ERROR] Could not download or initialize BAAI/bge-small-en-v1.5. Check internet access and retry.
    goto :FAIL
)
set "EMBED_STATUS=OK (downloaded/cached and verified: 384-dim)"

rem ----------------------------------------------------------------------------
rem 6. DATABASE & DIRECTORY SETUP
rem ----------------------------------------------------------------------------
:STEP_DB
echo.
echo [6/6] Initializing directories, Qdrant database, and SQLite audit history...

set "DB_STATUS_FILE=%TEMP%\acm_db_init_status.txt"
if exist "%DB_STATUS_FILE%" del /f /q "%DB_STATUS_FILE%" >nul 2>&1
"%VENV_PY%" -B -c "import os, sqlite3, sys, qdrant_client, audit_db, compliance_core; from dotenv import dotenv_values; from qdrant_client.http import models as rest_models; cfg=dotenv_values('.env'); q_path=cfg.get('QDRANT_PATH') or compliance_core.DEFAULT_QDRANT_DB_PATH; coll=cfg.get('QDRANT_COLLECTION') or compliance_core.DEFAULT_COLLECTION_NAME; os.makedirs(compliance_core.DEFAULT_POLICIES_DIR, exist_ok=True); os.makedirs(q_path, exist_ok=True); audit_db.init_audit_db(audit_db.DEFAULT_DB_PATH); conn=sqlite3.connect(audit_db.DEFAULT_DB_PATH); db_rows=conn.execute('SELECT COUNT(*) FROM audit_history').fetchone()[0]; conn.close(); client=qdrant_client.QdrantClient(path=q_path); exists=coll in [c.name for c in client.get_collections().collections]; _=(None if exists else client.create_collection(collection_name=coll, vectors_config=rest_models.VectorParams(size=384, distance=rest_models.Distance.COSINE))); pts, dim=compliance_core.probe_qdrant_status(client, coll); client.close(); pol_cnt=len(os.listdir(compliance_core.DEFAULT_POLICIES_DIR)); q_state='preserved existing' if exists else 'initialized empty'; open(sys.argv[1],'w',encoding='utf-8').write(f'OK ({q_state} Qdrant {coll}: {pts} vectors, dim={dim}; SQLite: {db_rows} audit rows; policies/: {pol_cnt} files)')" "%DB_STATUS_FILE%"
if errorlevel 1 (
    if exist "%DB_STATUS_FILE%" del /f /q "%DB_STATUS_FILE%" >nul 2>&1
    set "DB_STATUS=ERROR: Database/directory initialization failed"
    echo [ERROR] Failed to initialize Qdrant or SQLite databases.
    goto :FAIL
)
set /p DB_STATUS=<"%DB_STATUS_FILE%"
if exist "%DB_STATUS_FILE%" del /f /q "%DB_STATUS_FILE%" >nul 2>&1
echo [%DB_STATUS%]

rem ----------------------------------------------------------------------------
rem 7. COMPLETION SUMMARY
rem ----------------------------------------------------------------------------
echo.
echo ============================================================================
echo   SETUP SUMMARY
echo ============================================================================
echo   Python Setup       : %PYTHON_STATUS%
echo   Dependencies       : %DEPS_STATUS%
echo   Environment (.env) : %ENV_STATUS%
echo   Ollama Service     : %OLLAMA_STATUS%
echo   Qwen3 LLM Model    : %QWEN_STATUS%
echo   Embedding Model    : %EMBED_STATUS%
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
echo   SETUP SUMMARY (INCOMPLETE)
echo ============================================================================
echo   Python Setup       : %PYTHON_STATUS%
echo   Dependencies       : %DEPS_STATUS%
echo   Environment (.env) : %ENV_STATUS%
echo   Ollama Service     : %OLLAMA_STATUS%
echo   Qwen3 LLM Model    : %QWEN_STATUS%
echo   Embedding Model    : %EMBED_STATUS%
echo   Databases ^& Paths  : %DB_STATUS%
echo ============================================================================
echo.
echo [ERROR] Setup failed or was cancelled. Please address the issue above and
echo         re-run install.bat.
echo.
if not "%NO_PAUSE%"=="1" pause
endlocal
exit /b 1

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
