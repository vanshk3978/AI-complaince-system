"""Desktop Application Launcher for AI Compliance & Policy Drift Monitor.

Runs the compliance monitor as a standalone native desktop window (not in a browser),
with 100% offline guarantees (Ollama local inference + local embeddings + local Qdrant).
"""

import os
import sys
import time
import socket
import urllib.request
import subprocess

# Enforce 100% offline execution across all HuggingFace and PyTorch libraries
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"


def is_port_in_use(port: int) -> bool:
    """Check if a specific localhost port is in use."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) == 0


def find_free_port(preferred: int = 8501) -> int:
    """Find a free port starting with the preferred port."""
    if not is_port_in_use(preferred):
        return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def check_and_start_ollama():
    """Ensure the local Ollama service is running on port 11434 with zero-delay polling."""
    probe_url = "http://127.0.0.1:11434/api/tags"
    try:
        req = urllib.request.Request(probe_url)
        with urllib.request.urlopen(req, timeout=1.0):
            print("[OK] Local Ollama service is active.")
            return
    except Exception:
        print("[!] Ollama not detected on port 11434. Starting Ollama in background...")
        try:
            subprocess.Popen(
                ["ollama", "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
            )
            # Fast-poll every 100ms instead of a slow fixed sleep
            probe_start = time.time()
            while time.time() - probe_start < 3.5:
                try:
                    req = urllib.request.Request(probe_url)
                    with urllib.request.urlopen(req, timeout=0.5):
                        print("[OK] Local Ollama service initialized.")
                        return
                except Exception:
                    time.sleep(0.1)
        except Exception as err:
            print(f"[WARN] Could not auto-start Ollama: {err}. Please ensure Ollama is installed.")


def wait_for_streamlit(url: str, timeout: float = 18.0) -> bool:
    """Poll Streamlit health endpoint until ready (high-frequency poll for fast startup)."""
    start_time = time.time()
    health_url = f"{url.rstrip('/')}/_stcore/health"
    while time.time() - start_time < timeout:
        try:
            req = urllib.request.Request(health_url)
            with urllib.request.urlopen(req, timeout=0.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.08)
    return False


def launch_native_window(url: str):
    """Open the application inside a native desktop window (no browser tabs/bars)."""
    try:
        import webview
        # Enable browser file downloads (PDF, CSV, JSON, certificates) inside pywebview Edge WebView2
        webview.settings["ALLOW_DOWNLOADS"] = True
        print("[OK] Launching native application window...")
        window = webview.create_window(
            title="AI Compliance & Policy Drift Monitor",
            url=url,
            width=1340,
            height=900,
            min_size=(980, 680),
            confirm_close=False,
            text_select=True,
        )
        webview.start()
        return True
    except Exception as err:
        print(f"[INFO] Native window loader encountered: {err}")
        print("[INFO] Falling back to standalone App Window mode...")
        # Fallback to Chromium standalone app window (no tabs, no URL bar)
        edge_path = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
        chrome_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
        
        if os.path.exists(edge_path):
            subprocess.run([edge_path, f"--app={url}", "--window-size=1340,900"])
            return True
        elif os.path.exists(chrome_path):
            subprocess.run([chrome_path, f"--app={url}", "--window-size=1340,900"])
            return True
        else:
            import webbrowser
            webbrowser.open(url)
            return False


def main():
    print("=" * 60)
    print("Starting AI Compliance & Policy Drift Monitor (Desktop App)")
    print("100% Offline Mode: Local LLM + Local Embeddings + Local Qdrant")
    print("=" * 60)

    # 1. Initialize empty workspace folders & SQLite DB schema if missing (zero test seeding)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(script_dir, "policies"), exist_ok=True)
    os.makedirs(os.path.join(script_dir, "qdrant_db"), exist_ok=True)
    try:
        import audit_db
        audit_db.init_audit_db(os.path.join(script_dir, "audit_history.db"))
    except Exception as db_err:
        print(f"[WARN] Could not pre-initialize audit_history.db: {db_err}")

    # 2. Start Ollama if not running
    check_and_start_ollama()

    # 3. Allocate port
    port = find_free_port(8501)
    app_url = f"http://127.0.0.1:{port}"

    # 4. Start headless Streamlit server
    main_py = os.path.join(script_dir, "ai_studio_code.py")

    cmd = [
        sys.executable,
        "-m", "streamlit", "run", main_py,
        f"--server.port={port}",
        "--server.address=127.0.0.1",
        "--server.headless=true",
        "--server.fileWatcherType=none",
        "--server.runOnSave=false",
        "--server.maxUploadSize=2048",
        "--server.maxMessageSize=2048",
        "--client.toolbarMode=minimal",
        "--browser.gatherUsageStats=false",
    ]

    print(f"[OK] Starting local compliance engine on {app_url}...")
    server_process = subprocess.Popen(
        cmd,
        cwd=script_dir,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
    )

    try:
        # 5. Wait for server readiness (allow ample time for cold BGE embedding import)
        ready = wait_for_streamlit(app_url, timeout=30.0)
        if not ready:
            print("[WARN] Server readiness probe timed out; launching window anyway...")
        print(f"[OK] Application ready at: {app_url}")

        # 6. Open desktop app window / browser fallback (blocks until user closes window)
        launch_native_window(app_url)

    finally:
        # 6. Clean shutdown of the server when window is closed
        print("\n[INFO] Closing AI Compliance engine...")
        try:
            server_process.terminate()
            server_process.wait(timeout=3)
        except Exception:
            server_process.kill()
        print("[OK] Application shut down cleanly.")


if __name__ == "__main__":
    main()
