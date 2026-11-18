# 🛡️ AI Compliance & Policy Drift Monitor

An enterprise-grade, **100% offline local AI platform** that detects compliance conflicts and policy drift between internal company documents and emerging statutory regulations.

Built with **LlamaIndex Core**, **Ollama** (`qwen3:1.7b`), **HuggingFace Embeddings** (`bge-small-en-v1.5`), local **Qdrant Vector DB**, and **SQLite** (`audit_history.db`).

---

## Key Features

* **Multi-Format & Multi-PDF Regulatory Auditing**: Audit against policies via direct text entry or directly upload regulatory documents (`.pdf`, `.txt`, `.md`). Upload 2 or more distinct PDFs to audit separately or merge into one unified compliance pass.
* **100% On-Device Offline Execution**: No third-party API keys required; zero cloud data exfiltration for confidential legal documents.
* **Full-Corpus Search**: Evaluates **100% of all indexed policy chunks** across the collection without arbitrary Top-K truncation.
* **Hallucination Verification**: Verifies LLM-cited clauses against retrieved source chunks to eliminate hallucinated policy text.
* **Multi-Tab SaaS Dashboard**:
  * 🔍 **Tab 1: Real-Time & Batch Audit Orchestration**: Single regulation analysis, multi-PDF comparison, and multi-clause batch suites.
  * 📜 **Tab 2: Audit History Tracker**: Filterable audit log with single-entry deletion, purge maintenance, and 1-click **PDF / CSV / JSON** exports.
  * 📊 **Tab 3: Compliance Health Score & Analytics**: Real-time compliance health percentage, high-risk policy matrix, and trajectory stream.
  * 🚨 **Tab 4: Continuous Policy Drift Monitor**: Evaluates emerging statutory revisions (*Digital Privacy Act 2026*, *EU AI Act 2026*, *NIST CSF 2.0*).
* **Policy Documents Manager**: Preview text of indexed documents and manage policies directly in the sidebar.
* **Formal PDF Compliance Certificates**: Generate printable PDF audit certificates and multi-audit summary reports via ReportLab.

---

## Technical Architecture

```
./policies/*.txt (.pdf, .md)
        │
        ▼
SimpleDirectoryReader  ──▶  SentenceSplitter (512 tokens / 64 overlap)
        │
        ▼
HuggingFaceEmbedding (BAAI/bge-small-en-v1.5, 384-dim, on-device)
        │
        ▼
Local Qdrant DB (./qdrant_db/ - collection: 'policies')
        │
        ▼ (at query time)
Regulation Text  ──▶  Search ALL Chunks  ──▶  Ollama (qwen3:1.7b)  ──▶  JSON Verification
        │
        ▼
SQLite Audit History (./audit_history.db)  ──▶  Multi-Tab Streamlit UI + PDF Reports
```

---

## Quick Start

### 1. Requirements
* Windows 10/11
* Python 3.9+
* [Ollama](https://ollama.com/) running locally with model pulled:
  ```bash
  ollama pull qwen3:1.7b
  ```

### 2. Launch the Application
Double click:
```bash
start_app.bat
```
Or run directly in terminal:
```bash
venv\Scripts\activate
streamlit run ai_studio_code.py
```

### 3. Run Automated Tests
```bash
.\venv\Scripts\python.exe -m unittest tests/test_audit_db.py
.\venv\Scripts\python.exe -m unittest tests/test_compliance_engine.py
```

---

## Team & Project Information
* **Course**: MDC-AI-301 2025 — CSE AI&ML (3rd Semester)
* **Supervisor**: Sidharth
* **Team**: Vansh (2025a6r057) & Suchitra (2025a6r052)
* **Viva Guide**: See [`docs/final/VIVA_DEMO_GUIDE.md`](docs/final/VIVA_DEMO_GUIDE.md) for speaking notes and sample Q&A.
