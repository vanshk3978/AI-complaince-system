# AI Compliance & Policy Drift Monitor — Project Overview

## Executive Summary
An enterprise-grade, 100% offline compliance intelligence and regulatory drift platform. It continuously detects statutory compliance gaps between internal company policies and newly enacted regulations using semantic vector embeddings, full-corpus retrieval, and local LLM analysis with automated citation verification.

**Status**: Phase 1 Complete ✅ | Phase 2 Complete ✅ | Production Polish Complete ✅  
**Team**: Vansh (2025a6r057) & Suchitra (2025a6r052)  
**Course**: MDC-AI-301 2025 (3rd Semester Project) — CSE AI&ML  
**Supervisor**: Sidharth  
**Tech Stack**: Streamlit + LlamaIndex Core + Ollama (`qwen3:1.7b`) + HuggingFace Embeddings (`bge-small-en-v1.5`) + Qdrant Vector DB (Local) + SQLite (`audit_history.db`) + ReportLab (PDF)

---

## Technical Architecture

```
User Input (Statutory Regulation or Batch Clauses)
    ↓
Local HuggingFace Embeddings (BAAI/bge-small-en-v1.5, 384-dim, on-device)
    ↓
Local Qdrant Vector Database (Search ALL indexed policy chunks across collection)
    ↓
LlamaIndex VectorStoreIndex + ResponseMode.SIMPLE_SUMMARIZE
    ↓
Local LLM via Ollama (qwen3:1.7b / qwen3:8b, zero-temp deterministic generation)
    ↓
Deterministic JSON Parsing + Algorithmic Citation Verification (verify_finding_evidence)
    ↓
SQLite Audit History Persistence (audit_history.db)
    ↓
Streamlit Multi-Tab Dashboard & PDF/CSV/JSON Exporters
```

---

## Core Capabilities & Features

### 1. Ingestion & Document Management
- **Universal Policy Ingestion**: Reads `.txt`, `.pdf`, and `.md` policies via LlamaIndex `SimpleDirectoryReader`.
- **Semantic Chunking**: 512-token chunks with 64-token overlap (`SentenceSplitter`) to preserve legal context across boundaries.
- **Local Embedding Vectorization**: 384-dimensional dense vectors generated locally on-device.
- **Sidebar Document Manager**: Interactive document inspector allowing users to preview policy text directly in the UI, inspect indexing status, or delete files with immediate index rebuild.

### 2. Live Real-Time & Batch Regulatory Audit (Tab 1)
- **Direct PDF/Text Regulation Ingestion**: Check compliance via manual text entry or directly upload regulatory documents (`.pdf`, `.txt`, `.md`).
- **Multi-PDF Comparison & Auditing**: Upload 2 or more distinct regulatory PDFs at once; audit individual documents selectively or merge all into a single unified regulatory audit.
- **Full-Corpus Search**: Evaluates **100% of all indexed policy chunks** across all company documents dynamically.
- **Hallucination Verification**: Verifies every quotation cited by the LLM against retrieved source chunks to eliminate hallucinated clauses.
- **Batch Regulatory Clause Audit**: Evaluate multi-clause statutory suites or multiple uploaded regulatory PDFs in a single batch (with live progress bar, batch compliance percentage, and 1-click batch PDF export).

### 3. Audit History Tracker (Tab 2)
- **SQLite Engine (`audit_db.py`)**: Persists every audit execution with timestamp, regulation snippet, verdict, verified findings, latency, model used, and policy sources.
- **History Management**: Filter by verdict (`ALL`, `NON_COMPLIANT`, `COMPLIANT`, `INSUFFICIENT_EVIDENCE`), keyword search, expandable findings, and single-record deletion.
- **1-Click Data Exporters**:
  - 📥 **Export CSV**: Complete spreadsheet log for spreadsheet analysis.
  - 📥 **Export JSON**: Structured records for external system ingestion.
  - 📥 **Export PDF Report**: Executive multi-audit compliance summary report.
  - 📄 **Single-Audit PDF Certificate**: Formal printable compliance certificate per individual audit.

### 4. Compliance Health Score & Risk Analytics (Tab 3)
- **Executive Health Index**: Overall organizational compliance percentage with standardized rating bands (`EXCELLENT`, `MODERATE`, `HIGH DRIFT RISK`, `CRITICAL`).
- **High-Risk Policy Matrix**: Identifies internal policy documents generating the highest frequency of statutory violations.
- **Audit Trajectory Stream**: 10-audit historical pass/fail stream and cumulative pass rate progress bar.

### 5. Continuous Policy Drift Monitor (Tab 4)
- **Proactive Statutory Benchmarks**: Pre-loaded with emerging legislative revisions (*Digital Privacy Act 2026*, *EU AI Act 2026*, *NIST CSF 2.0 Vendor MFA*).
- **Drift Severity Classification**: Immediate classification into **Critical Drift**, **Zero Drift (Compliant)**, or **Insufficient Evidence**.

---

## Project Structure

```
ai-compliance-monitor/
├── ai_studio_code.py            # Main Streamlit application with multi-tab UI
├── audit_db.py                  # SQLite persistence, health scoring & PDF exporter
├── desktop_app.py               # Standalone desktop window launcher
├── start_app.bat                # Windows 1-click execution script
├── requirements.txt             # Project dependencies
├── .env                         # Local environment configuration
├── policies/                    # Internal company policy documents
│   ├── POL-001-data-retention.txt
│   ├── POL-002-ai-systems.txt
│   └── POL-003-vendor-security.txt
├── qdrant_db/                   # Local vector database storage
├── audit_history.db             # Local SQLite compliance audit records
├── tests/                       # Automated test suite
│   ├── test_compliance_engine.py
│   ├── test_audit_db.py
│   └── test_pipeline.py
└── docs/final/                  # Submission & viva documentation
    ├── PROJECT_PLAN.md
    └── VIVA_DEMO_GUIDE.md
```

---

## How to Run

### Option 1: Native Windows Launcher (Recommended)
Double-click:
```powershell
.\start_app.bat
```

### Option 2: Direct Streamlit Run
```powershell
.\venv\Scripts\streamlit.exe run ai_studio_code.py
```

### Option 3: Run Test Suite
```powershell
.\venv\Scripts\python.exe -m unittest tests/test_audit_db.py
.\venv\Scripts\python.exe -m unittest tests/test_compliance_engine.py
```
