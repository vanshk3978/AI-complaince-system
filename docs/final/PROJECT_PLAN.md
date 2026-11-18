# AI Compliance & Policy Drift Monitor

Student Names: Vansh and Suchitra  
Roll Numbers: Vansh - 2025a6r057, Suchitra - 2025a6r052  
Class and Section: CSE AI&ML  
Course Name: MDC-AI-301 2025 - Artificial Intelligence and Machine Learning  

# Project Plan

Prepared for: Sidharth  
Submission: 3rd Semester Project

## 1. Project Summary

The AI Compliance & Policy Drift Monitor is a Streamlit application that checks whether internal company policies match new regulations. The app reads policy documents, stores them in a vector database, retrieves the most relevant policy sections, and uses Gemini AI to generate a compliance result.

Our project has been completed across two core engineering phases and a final polish phase:

- Phase 1: Understand, re-architect, and optimize the local offline AI pipeline for technical viva. [COMPLETED ✅]
- Phase 2: Implement Audit History Tracker, Compliance Health Score Dashboard, and Continuous Policy Drift Monitor. [COMPLETED ✅]
- Phase 3: Add Batch Regulatory Clause Audits, Document Management UI, and Formal PDF Compliance Certificates. [COMPLETED ✅]

## 2. Phase 1: Code Comprehension & Technical Viva

Before modifying the application, we will study the current codebase and prepare to explain how it works.

### 2.1 Ingestion Pipeline

We will explain how policy documents enter the system:

- Policy files are stored in the `policies/` folder or uploaded from the Streamlit sidebar.
- The app reads these files using LlamaIndex.
- Large documents are divided into smaller chunks before indexing.
- Chunk size decides how much text is stored in one searchable unit.
- Chunk overlap keeps some repeated text between chunks so important meaning is not lost.

Simple explanation: the app breaks big policy files into smaller meaningful parts so they can be searched more accurately.

### 2.2 Vector Database and Search

We will explain how Qdrant is used:

- Each policy chunk is converted into a numerical vector using Gemini embeddings.
- These vectors are saved locally in Qdrant under the `qdrant_db/` folder.
- When a new regulation is entered, it is also converted into a vector.
- Qdrant compares the regulation vector with stored policy vectors and returns the most similar policy sections.
- This is semantic search, meaning it searches by meaning instead of only matching exact words.

Simple explanation: the app does not work like normal keyword search. It searches for policy text that has a similar meaning to the new regulation.

### 2.3 Deterministic Prompting and JSON Output

We will explain why the AI response must follow a fixed format:

- The app expects fields like `status`, `conflicting_text`, `reason`, and `recommended_action`.
- The AI must return strict JSON so the Streamlit UI can read and display the result correctly.
- A zero-temperature or low-temperature setting helps keep the output stable and predictable.
- This is important because the UI uses the `status` field to show whether the policy is compliant or non-compliant.

Simple explanation: the AI must answer in a fixed format so the app can understand the result without confusion.

## 3. Phase 2: Core Engineering Enhancement

### Chosen Enhancement: Audit History Tracker

Currently, the app shows the result of a compliance check, but it does not provide a proper dashboard to review previous checks. We will improve the application by adding an Audit History Tracker.

This feature will:

- Save every compliance check.
- Store the result in a local database.
- Show previous audit results in a dashboard.
- Allow filtering by compliant and non-compliant results.
- Allow users to review old findings and recommendations.

### Why This Enhancement Is Useful

Compliance work is not only about checking one regulation once. Teams need records of past checks so they can track policy drift over time. The Audit History Tracker makes the project more practical because users can see what was checked earlier, what issues were found, and what actions were recommended.

### Planned Technical Approach

We will use a local SQLite database named `audit_history.db`.

Each saved audit can include:

- Date and time of audit.
- Regulation text or summary.
- Compliance status.
- Conflicting policy text.
- AI-generated reason.
- Recommended action.
- Model used.
- Number of vectors stored during the check.

The Streamlit UI will include a new dashboard section where users can view the saved audit records.

## 4. Timeline

| Week | Work Planned | Output |
|---|---|---|
| Week 1 | Study existing codebase | Understand app structure, files, and workflow |
| Week 2 | Prepare technical viva explanation | Explain ingestion, vector search, Qdrant, and JSON prompting |
| Week 3 | Build audit history database | SQLite table and functions to save/read audits |
| Week 4 | Build dashboard UI | Audit history dashboard with filters and details |
| Week 5 | Testing and improvements | Test saving, viewing, filtering, and error handling |
| Week 6 | Final preparation | Documentation, screenshots, demo flow, and viva practice |

## 5. Team Responsibilities

| Member | Responsibilities |
|---|---|
| Vansh | Understand the main application flow, Streamlit UI, Qdrant vector search, integration of audit history, and final demo preparation |
| Suchitra | Understand ingestion, chunking, deterministic JSON prompting, audit database testing, documentation, and viva notes |

Both members will be able to explain the complete project, but each member will take primary responsibility for the areas listed above.

## 6. Demo Flow

During the project demonstration, we will show:

1. How policy files are uploaded or stored in the `policies/` folder.
2. How the vector index is rebuilt.
3. How the app searches relevant policy sections using Qdrant.
4. How a new regulation is checked for compliance.
5. How the AI returns a structured JSON result.
6. How the new Audit History Tracker saves and displays previous checks.

## 7. Final Project Deliverables (Completed ✅)

All required deliverables have been implemented, tested, and verified:

- ✅ **Working AI Compliance & Policy Drift Monitor**: Full local Streamlit UI and native desktop launcher.
- ✅ **Offline Engine**: 100% on-device inference via Ollama (`qwen3:1.7b`), local HuggingFace embeddings (`bge-small-en-v1.5`), and embedded Qdrant vector database.
- ✅ **Audit History Tracker (Phase 2A)**: Local SQLite database (`audit_history.db`) with auto-saving, status filtering, and keyword search.
- ✅ **Compliance Health Score Dashboard (Phase 2B)**: Overall organization compliance rating %, risk matrix for high-conflict documents, and 10-audit trajectory stream.
- ✅ **Continuous Policy Drift Monitor (Phase 2C)**: Proactive evaluation against emerging regulatory benchmarks with severity indicators.
- ✅ **Batch Regulatory Clause Audit & Document Manager**: Multi-clause batch suite evaluation and in-app policy file preview and deletion.
- ✅ **Multi-Format Export Engine**: 1-click downloads for PDF reports, single-audit PDF certificates, CSV tables, and JSON records.
- ✅ **Automated Testing Suite**: 13 unit tests passing across `tests/test_audit_db.py` and `tests/test_compliance_engine.py`.
- ✅ **Viva Defense Preparation**: Comprehensive guide in `docs/final/VIVA_DEMO_GUIDE.md` with demo flow script and 15 technical Q&A pairs.
