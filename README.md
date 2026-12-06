# 🛡️ AI Compliance & Policy Drift Monitor

An enterprise-grade, **100% offline local AI platform** for Windows that detects compliance conflicts and regulatory drift between your internal organization policies and emerging statutory mandates.

Built with **Streamlit**, **LlamaIndex Core**, **Ollama** (`qwen3:8b`), **HuggingFace Embeddings** (`BAAI/bge-small-en-v1.5`), local **Qdrant Vector DB**, **SQLite** (`audit_history.db`), and **ReportLab**.

---

## Key Features

* **Dual-Interface Workspace (Beginner & Advanced Modes)**: Opens in **Beginner Mode** by default for guided step-by-step auditing and switches seamlessly to **Advanced Mode** (persisted in `.env`) without losing uploaded files or active audit results.
  * **7 Workspaces**:
    * *Beginner*: `Home` · `Check a Document` · `My Policies` · `Results & Insights` · `Policy Changes` · `Reports` · `System Status`
    * *Advanced*: `Overview` · `Compliance Audit` · `Policy Library` · `Intelligence & Analytics` · `Regulatory Drift` · `Reports & Certificates` · `System Health`
* **Upload-First Document Workflow**: Starts clean with no preloaded sample policies or mock audit records. Upload `.pdf`, `.txt`, or `.md` internal policy files into **Policy Library / My Policies**, then index directly into local Qdrant.
* **Multi-Format & Multi-PDF Regulatory Auditing**: Audit single regulations (`.pdf`, `.txt`, `.md`, or pasted text), batch regulatory suites, or 2+ uploaded regulatory PDFs selectively or merged.
* **Hybrid Full-Corpus RAG & Page Citations**: Uses `SentenceSplitter` (`512` tokens / `64` overlap), per-page PDF extraction (`pypdf`), and full-corpus semantic + lexical keyword/bigram ranking to preserve exact filename and `Page N` attributions.
* **Evidence Verification & Deterministic Consolidation**: Verifies LLM quotations verbatim against retrieved chunks (including numeric/date and negation guards), normalizes equivalent temporal/quantitative units, and consolidates multi-clause outcomes into `COMPLIANT`, `NON_COMPLIANT`, or `INSUFFICIENT_EVIDENCE`.
* **Regulatory Drift & Analytics**: Evaluates statutory benchmarks (*Digital Privacy Act 2026*, *EU AI Act 2026*, *NIST CSF 2.0*) and computes compliance health index, risk distribution, and audit trajectories.
* **Audit Persistence & Multi-Format Exports**: Stores audit records locally in SQLite (`audit_history.db`) with single-audit **Compliance Certificates** (qualifying `COMPLIANT` audits), **Discrepancy / Batch / History PDFs**, **CSV** (formula-sanitized), and **JSON** downloads.
* **100% On-Device Privacy**: Runs completely offline after initial model setup with zero cloud AI API calls.

---

## Technical Architecture

```text
Uploaded Policies (./policies/*.pdf, *.txt, *.md)
        │
        ▼
Per-Page PDF & Text Extraction ──▶ SentenceSplitter (512 tokens / 64 overlap)
        │
        ▼
Local Embeddings (BAAI/bge-small-en-v1.5, 384-dim) ──▶ Local Qdrant DB (./qdrant_db/, collection: 'policies')
        │
        ▼ (at audit time)
Regulatory Input ──▶ Full-Corpus Hybrid Retrieval ──▶ Ollama (qwen3:8b, deterministic JSON)
        │
        ▼
Evidence & Numeric/Negation Verification + Verdict Consolidation
        │
        ▼
SQLite Audit History (./audit_history.db) ──▶ Beginner/Advanced Desktop UI + PDF/CSV/JSON Reports
```

---

## Quick Start (Windows)

### Prerequisites
* Windows 10 / 11 (8–10 GB free disk space recommended for Python packages, Ollama, and local models)
* **Python 3.9+** (recommended 3.10–3.12, with **"Add python.exe to PATH"** checked during install)

### 1. First-Time Automated Setup
Clone the repository and double-click `install.bat` (or run it in terminal):
```bat
git clone <your-repo-url>
cd ai-compliance-monitor
install.bat
```
`install.bat` handles end-to-end setup automatically without overwriting existing `.env` or user databases:
* Verifies Python 3.9+, creates/activates `venv`, upgrades `pip`, and installs [requirements.txt](requirements.txt) (skipping reinstall when already satisfied).
* Creates `.env` from [`.env.example`](.env.example) if missing.
* Detects Ollama (or downloads the official Windows installer from `https://ollama.com/download/OllamaSetup.exe` and asks confirmation before running) and starts the local Ollama service.
* Verifies `qwen3:8b` in Ollama (asking confirmation before pulling if missing) and verifies/caches `BAAI/bge-small-en-v1.5`.
* Initializes empty `policies/`, `./qdrant_db` (`policies` collection, 384-dim `Cosine`), and `./audit_history.db` (zero mock data).

### 2. Launch the Application (Offline Desktop App)
Double-click `start_app.bat` (or run `.\start_app.bat`):
* Sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` for strictly offline execution.
* Activates `venv`, starts Ollama if needed, launches headless Streamlit on a free localhost port, and opens the native desktop window via `desktop_app.py`.

Or launch Streamlit directly in a browser:
```bat
venv\Scripts\activate
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
streamlit run ai_studio_code.py
```

---

## Running Automated Tests & Benchmarks

Run the complete test suite (`44` tests across all `4` test modules):
```bat
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
.\venv\Scripts\python.exe -m unittest discover tests -v
```
Or run individual test modules:
* `tests/test_audit_db.py` — SQLite persistence, health score, formula sanitization, PDF/CSV/JSON exports
* `tests/test_compliance_engine.py` — PDF extraction, page citations, hybrid RAG, evidence verification, verdict consolidation
* `tests/test_dual_interface.py` — Beginner & Advanced UI navigation, clean startup, exports, persistence
* `tests/test_pipeline.py` — Local embedding, Qdrant storage, Ollama reachability, privacy audit

Run the isolated RAG & LLM benchmark suite (uses backed-up sample policies if `./policies/` is empty):
```bat
.\venv\Scripts\python.exe evals/run_evaluation.py
```

---

## Project Structure

```text
ai-compliance-monitor/
├── install.bat              # Automated Windows first-time setup & verification
├── start_app.bat            # Offline desktop launcher
├── desktop_app.py           # Native desktop window + Ollama/Streamlit process wrapper
├── ai_studio_code.py        # Streamlit Beginner & Advanced dual-mode application
├── compliance_core.py       # PDF/text ingestion, hybrid RAG, verification & consolidation
├── audit_db.py              # SQLite history store, health scoring & PDF/CSV/JSON exports
├── ui_theme.py              # Design tokens, styled UI components & Altair charts
├── requirements.txt         # Python dependencies
├── .env.example             # Configuration template (copied to .env by install.bat)
├── .streamlit/config.toml   # Streamlit theme and server configuration
├── policies/                # Uploaded internal policy documents (empty by default)
├── qdrant_db/               # Local vector database storage
├── audit_history.db         # Local SQLite audit history database
├── evals/                   # Isolated RAG/LLM evaluation runner & benchmark results
├── tests/                   # Automated unit, UI, and end-to-end tests
└── docs/final/              # Submission documents, PROJECT_PLAN.md & VIVA_DEMO_GUIDE.md
```

---

## Team & Project Information
* **Course**: MDC-AI-301 2025 — CSE AI&ML (3rd Semester)
* **Supervisor**: Sidharth
* **Team**: Vansh (`2025a6r057`) & Suchitra (`2025a6r052`)
* **Project Docs & Viva Guide**: See [`docs/final/PROJECT_PLAN.md`](docs/final/PROJECT_PLAN.md) and [`docs/final/VIVA_DEMO_GUIDE.md`](docs/final/VIVA_DEMO_GUIDE.md).
