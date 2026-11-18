# AI Compliance & Policy Drift Monitor — Technical Viva & Demo Guide

**Course:** MDC-AI-301 2025 — Artificial Intelligence and Machine Learning (3rd Semester)  
**Department:** Computer Science & Engineering (AI & ML)  
**Supervisor:** Sidharth  
**Project Team:**  
- **Vansh** (Roll No: 2025a6r057) — *Frontend UI, Vector Search Architecture, System Integration, Policy Drift Monitor*  
- **Suchitra** (Roll No: 2025a6r052) — *Ingestion Pipeline, Embeddings & Chunking, Deterministic JSON Prompting, Audit Database & Testing*  

---

## 1. Executive Summary & 30-Second Elevator Pitch

> *"The AI Compliance & Policy Drift Monitor is an enterprise-grade, 100% offline compliance intelligence platform. It bridges the gap between newly enacted statutory regulations and internal company policies. Using local HuggingFace embeddings (`bge-small-en-v1.5`), an on-disk Qdrant vector database, and local LLM inference via Ollama (`qwen3:1.7b`), the system semantically searches all internal company policies, verifies citations against source evidence to eliminate hallucinations, logs historical audits in SQLite, calculates real-time organizational compliance health scores, proactively detects regulatory policy drift, and exports formal PDF/CSV audit reports."*

---

## 2. End-to-End Technical Architecture

```
┌────────────────────────────────────────────────────────────────────────┐
│                        1. Ingestion Pipeline                           │
│  ./policies/*.txt (.pdf, .md)                                          │
│       │                                                                │
│       ▼                                                                │
│  SimpleDirectoryReader ──▶ SentenceSplitter (512 tokens / 64 overlap) │
│       │                                                                │
│       ▼                                                                │
│  HuggingFaceEmbedding (BAAI/bge-small-en-v1.5, 384-dim)                │
│       │                                                                │
│       ▼                                                                │
│  Local Qdrant Vector Store (./qdrant_db/ - collection: 'policies')     │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
┌───────────────────────────────────▼────────────────────────────────────┐
│                  2. Full-Corpus Retrieval & Verification                │
│  Statutory Regulation Text (Single Clause or Multi-Clause Batch)       │
│       │                                                                │
│       ▼                                                                │
│  LlamaIndex Query Engine (Search ALL Indexed Points across Collection) │
│       │                                                                │
│       ▼                                                                │
│  Local LLM via Ollama (qwen3:1.7b, deterministic temp=0)              │
│       │                                                                │
│       ▼                                                                │
│  Structured JSON Output (Verdict, Reason, Findings, Remediation)       │
│       │                                                                │
│       ▼                                                                │
│  Hallucination Verifier (verify_finding_evidence across source nodes)  │
└───────────────────────────────────┬────────────────────────────────────┘
                                    │
┌───────────────────────────────────▼────────────────────────────────────┐
│                  3. Persistence, Scoring & Export                      │
│  SQLite Audit History (./audit_history.db)                             │
│       │                                                                │
│       ├─▶ Tab 1: Live Real-Time & Batch Audit Orchestrator             │
│       ├─▶ Tab 2: Audit History Tracker (Filter, Search, Manage)        │
│       ├─▶ Tab 3: Compliance Health Score & High-Risk Policy Matrix     │
│       ├─▶ Tab 4: Continuous Policy Drift Monitor                       │
│       └─▶ Report Exporters: 1-Click PDF / CSV / JSON Downloads        │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Live Demonstration Script (Step-by-Step)

Follow these 6 steps during the viva presentation:

### Step 1: System Readiness & Policy Document Management
1. Show the **Left Sidebar**:
   - Point out **Local AI Status**: Ollama connected, `qwen3:1.7b` active, Local embeddings (384-dim), Qdrant points loaded.
   - Point out the **Policy Documents Manager**:
     - Expand `POL-001-data-retention.txt` to preview text directly in the UI.
     - Show that documents can be previewed or deleted without touching the filesystem.
   - Click **"🔄 Rebuild Vector Index"** to show instant chunking, embedding generation, and Qdrant persistence.

### Step 2: Live Real-Time Compliance Audit (Tab 1)
1. Stay on **Tab 1: 🔍 Real-Time Compliance Audit**.
2. Explain the **Dual Input Modes**:
   - **✍️ Direct Text Entry**: For manual typing or pasting statute clauses (keep the default mock regulation: *Digital Privacy Act of 2026 (Section 4.1: 30-day permanent deletion)*).
   - **📄 Upload Document (PDF / TXT / MD)**: Mention that users can upload **1 or 2+ distinct regulatory PDFs** to audit separately or merge and audit against all indexed policies.
3. Click **"Run Compliance Analysis"**.
4. Show the result:
   - **Verdict**: `🚨 NON-COMPLIANT`
   - **Executive Summary**: Explains that company policy soft-deletes and archives data for 12 months, violating the 30-day rule.
   - **Verified Findings**: Show the exact verbatim quotation from `POL-001-data-retention.txt` and the `✓ Evidence Status: Verified verbatim` badge.
   - **Performance Breakdown**: Point out that the query evaluated **all indexed policy chunks** across the collection.

### Step 3: Batch Regulatory Clause Audit (Tab 1 Mode Toggle)
1. Switch the radio toggle at the top of Tab 1 to **"📚 Batch Regulatory Clause Audit"**.
2. In the "Select Regulatory Suite Source" dropdown, highlight that auditors can:
   - Run pre-configured statutory suites (e.g., `Digital Privacy & Consent Omnibus`).
   - Or upload **multiple regulatory PDFs/text files** (e.g. 2 different regulatory acts) to audit every uploaded document in batch!
3. Select the suite: `Digital Privacy & Consent Omnibus (2 Clauses)`.
4. Click **"⚡ Run Full Batch Compliance Evaluation"**.
5. Show the live progress bar evaluating each statutory clause in sequence.
6. Review the **Batch Summary Banner**:
   - Shows total clauses, pass/fail count, batch compliance percentage, and latency.
   - Click **"📥 Download Batch Audit Report (PDF)"** to download the consolidated PDF report.

### Step 4: Audit History Tracker & Formal PDF Export (Tab 2)
1. Click **Tab 2: 📜 Audit History Tracker**.
2. Demonstrate how recent checks were automatically saved to `audit_history.db`.
3. Use the **Filter Verdict** dropdown (`NON_COMPLIANT` vs `COMPLIANT`).
4. Type a keyword into the **Search Audits** box (e.g., `"Privacy"`).
5. Click **"📄 Download PDF Certificate"** on an individual audit entry to show the formal printable certificate.
6. Click **"📥 PDF"**, **"📥 CSV"**, or **"📥 JSON"** in the top export bar for multi-audit record dumps.

### Step 5: Compliance Health Score & Risk Matrix (Tab 3)
1. Click **Tab 3: 📊 Compliance Health Score**.
2. Show the **Compliance Health Index Banner** (e.g. `75.0% - MODERATE COMPLIANCE`).
3. Explain the **High-Risk Policy Matrix**:
   - Highlights that `POL-001-data-retention.txt` has the highest concentration of conflicts and requires immediate legal amendment.
4. Show the **10-audit trajectory stream** (color-coded PASS/FAIL badges) and pass-rate progress bar.

### Step 6: Proactive Policy Drift Monitor (Tab 4)
1. Click **Tab 4: 🚨 Policy Drift Monitor**.
2. Explain the concept of **Policy Drift**:
   - External laws evolve continuously while internal company policies stay static.
3. Select an emerging benchmark (e.g., `EU AI Act 2026 (Algorithmic Risk Governance)` or `NIST CSF 2.0 Vendor MFA`).
4. Click **"⚡ Run Instant Policy Drift Evaluation"**.
5. Show the drift impact classification (`🚨 CRITICAL DRIFT`, `🟢 ZERO POLICY DRIFT`, or `⚠️ INSUFFICIENT EVIDENCE`).

---

## 4. Team Responsibilities & Viva Speaking Roles

### Vansh's Speaking Topics:
1. **Frontend Architecture & Streamlit UI Engineering**:
   - Multi-tab architecture (Live Audit, Batch Suite, History Tracker, Health Score, Drift Monitor).
   - Glassmorphic SaaS CSS design system supporting adaptive dark/light themes.
   - Removal of arbitrary Top-K sliders to guarantee comprehensive policy corpus coverage.
2. **Qdrant Vector Database & Semantic Retrieval**:
   - Why dense vector cosine distance captures statutory conflicts that keyword search misses.
   - Collection indexing, dimension compatibility checks, and Windows SQLite file lock safety.
3. **Policy Drift Detection & Health Analytics**:
   - Formulating organizational compliance health as an aggregate metric.
   - Proactive versus reactive compliance screening.

### Suchitra's Speaking Topics:
1. **Document Ingestion & Chunking Strategy**:
   - LlamaIndex `SimpleDirectoryReader` and `SentenceSplitter`.
   - Why 512-token chunks with 64-token overlap preserve critical legal clauses across boundaries.
   - Local embedding generation via `BAAI/bge-small-en-v1.5` (384-dimensional dense vectors).
2. **Deterministic Prompting & Hallucination Prevention**:
   - Prompt engineering with strict JSON schemas and zero-temperature LLM generation.
   - Secondary verification algorithm ([`verify_finding_evidence`](file:///c:/ai-compliance-monitor/ai_studio_code.py#L277)) comparing LLM output verbatim against retrieved nodes.
3. **Database Architecture & PDF Reporting**:
   - SQLite schema (`audit_history.db`), indexing strategies, connection context managers.
   - Automated report compilation using ReportLab in-memory buffers.

---

## 5. Top 15 Technical Viva Questions & Answers

#### Q1: Why use semantic vector search instead of regex or traditional keyword search?
> **Answer:** Legal and compliance documents frequently use synonyms or conceptual phrasing. For example, a regulation might mandate *"permanent erasure within 30 days"*, while company policy states *"data is soft-deleted and archived for 12 months"*. Keyword matching fails because the words "erasure" and "archived" don't match, whereas semantic embeddings position both concepts close together in vector space.

#### Q2: What is chunk size and chunk overlap, and why 512 / 64?
> **Answer:** Chunk size determines how many tokens are packed into one indexable vector. 512 tokens provides sufficient context to capture a complete legal clause and its exceptions. Chunk overlap (64 tokens) prevents policy clauses that span across chunk boundaries from having their statutory meaning split in half.

#### Q3: Why did you remove the Top-K retrieval slider?
> **Answer:** In a compliance setting, retrieving only the top 2 or 3 nearest neighbors introduces blind spots. If an enterprise has 3 policies (Data Retention, AI Systems, Vendor Security) and an omnibus regulation touches all three, a Top-2 limit would completely ignore the third policy. Searching all indexed chunks ensures the LLM receives the full policy context.

#### Q4: How do you prevent LLM hallucinations in compliance verdicts?
> **Answer:** We employ two defense layers:
> 1. **Prompt Constraint:** The prompt explicitly instructs the LLM to use *only* evidence present in the retrieved context and output `INSUFFICIENT_EVIDENCE` if context is absent.
> 2. **Algorithmic Verification ([`verify_finding_evidence`](file:///c:/ai-compliance-monitor/ai_studio_code.py#L277)):** After parsing the LLM's JSON response, the system performs a substring and semantic check verifying that any text cited under `exact_quotation` actually exists verbatim in the retrieved chunks. If not, it flags the evidence as unverified.

#### Q5: Why run local models (Ollama + HuggingFace) instead of cloud APIs (OpenAI / Gemini)?
> **Answer:** Compliance and legal policies contain proprietary company secrets, customer data protocols, and confidential security procedures. Transmitting these documents to third-party cloud APIs poses serious confidentiality and regulatory compliance risks. Running 100% locally on-device guarantees zero data exfiltration.

#### Q6: How does the Compliance Health Score work?
> **Answer:** The Health Score is calculated from the SQLite audit database:
> $$\text{Health Score} = \left(\frac{\text{Compliant Audits}}{\text{Total Evaluated Audits}}\right) \times 100$$
> It maps into standardized risk bands: Excellent ($\ge 90\%$), Moderate ($\ge 75\%$), High Drift ($\ge 50\%$), and Critical ($< 50\%$).

#### Q7: What is Policy Drift?
> **Answer:** Policy drift is the gradual misalignment between static internal operating procedures and evolving statutory laws. Our Policy Drift Monitor actively screens new regulatory drafts against indexed policies to alert compliance officers *before* an enforcement deadline occurs.

#### Q8: How does the SQLite database avoid Windows file-locking errors?
> **Answer:** On Windows, SQLite locks files until connection handles are explicitly closed. We wrapped all database connections in Python context managers (`@contextmanager`) with explicit `try...finally: conn.close()` to ensure zero connection leaks.

#### Q9: What happens if an uploaded document is a PDF?
> **Answer:** LlamaIndex's `SimpleDirectoryReader` uses `pypdf` behind the scenes to extract raw textual streams from PDF pages, which are then routed into the `SentenceSplitter` and embedding pipeline.

#### Q10: How does the Batch Regulatory Clause Audit work?
> **Answer:** The batch engine takes a suite of statutory provisions (separated by `---`), iterates over each clause against the full policy corpus, collects structured JSON results, auto-saves each into SQLite, displays a consolidated summary score, and exports a unified PDF report.

#### Q11: What embedding model do you use and what is its dimension?
> **Answer:** We use `BAAI/bge-small-en-v1.5`, a high-efficiency BERT-based embedding model that outputs 384-dimensional dense vectors. It runs in milliseconds on CPU while maintaining top retrieval accuracy.

#### Q12: Why did you choose Qdrant over ChromaDB or FAISS?
> **Answer:** Qdrant runs as an embedded local instance without separate server processes, supports vector persistence across app restarts, handles metadata filtering, and provides production-ready APIs if scaled to cloud instances later.

#### Q13: How is the PDF report generated?
> **Answer:** We use ReportLab to dynamically construct structured PDF documents in an in-memory buffer (`io.BytesIO`). It formats the executive score, high-risk policy matrix, individual discrepancy tables, and legal disclaimers directly into printable bytes.

#### Q14: How does the system handle an incompatible embedding model change?
> **Answer:** The function [`check_index_compatibility`](file:///c:/ai-compliance-monitor/ai_studio_code.py#L173) compares the vector dimension of the active embedding model against the stored metadata in `index_metadata.json`. If a user switches from a 384-dim model to a 768-dim model, the UI displays an incompatibility warning and prompts the user to rebuild the index.

#### Q15: What are the main limitations and future improvements?
> **Answer:** Current limitations include CPU inference speed on older hardware and lack of multi-user authentication. Future improvements include automated webhooks for regulatory RSS feeds and enterprise SSO integration.

