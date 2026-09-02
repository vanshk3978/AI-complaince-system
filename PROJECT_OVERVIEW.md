# AI Compliance & Policy Drift Monitor - Project Overview

## Executive Summary
A B2B SaaS MVP that automatically detects compliance gaps between internal company policies and newly enacted regulations using AI embeddings, semantic search, and LLM analysis.

**Status**: Phase 1 Complete (MVP working) | Phase 2 In Progress (Audit History Tracker)  
**Team**: Vansh & Suchitra | Course: MDC-AI-301 2025 (3rd Semester Project)  
**Tech Stack**: Streamlit + LlamaIndex + Google Gemini + Qdrant Vector DB

---

## What the Project Does

### Core Workflow
1. **Ingestion Phase**
   - User places policy documents (.txt, .pdf, .md) in `./policies/` folder
   - App reads documents using LlamaIndex SimpleDirectoryReader
   - Text is split into chunks (512 tokens, 64 overlap)
   - Chunks are converted to 768-dim vectors using Google Gemini Embeddings
   - Vectors stored locally in Qdrant database (`./qdrant_db/`)

2. **Compliance Check Phase**
   - User pastes (or selects sample) regulation text
   - Regulation is vectorized using same embedding model
   - Qdrant semantic search retrieves top-4 most similar policy chunks
   - Retrieved chunks + regulation text sent to Gemini 1.5 Flash LLM
   - LLM returns structured JSON analysis

3. **Result Display**
   - **Status**: `✅ COMPLIANT` or `🚨 NON_COMPLIANT` badge
   - **Conflicting Text**: Exact policy clause that conflicts
   - **Analysis Reasoning**: Why compliant/non-compliant with citations
   - **Recommended Action**: Concrete steps for legal team
   - **Evidence Chunks**: Raw retrieved policy excerpts

### Sample Data
- **3 Pre-loaded Policies** in `./policies/`:
  - POL-001-data-retention.txt
  - POL-002-ai-systems.txt
  - POL-003-vendor-security.txt
- **Mock Regulation** for testing (Digital Privacy Act 2026)

---

## Technical Architecture

```
User Input (Regulation)
    ↓
Google Gemini Embeddings (text-embedding-004, 768-dim)
    ↓
Qdrant Semantic Search (top-4 chunks retrieval)
    ↓
LlamaIndex VectorStoreIndex + Retriever
    ↓
Gemini 1.5 Flash LLM (zero-temp JSON generation)
    ↓
JSON Output (status, conflicting_text, reason, recommended_action)
    ↓
Streamlit UI (Cards, badges, evidence display)
```

### Key Components

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Frontend** | Streamlit | Web UI with interactive compliance checks |
| **Embeddings** | Google Gemini Embedding 2 | Convert text to 768-dim vectors |
| **LLM** | Gemini 2.5 Flash | Analyze compliance, generate JSON output |
| **Vector DB** | Qdrant (local) | Store & retrieve policy embeddings |
| **Doc Processing** | LlamaIndex Core | Read, chunk, and index documents |
| **Chunking** | SentenceSplitter (512/64) | Split text into semantic chunks |

---

## Current Code Structure

### Main Files
- **`ai_studio_code.py`**: Core backend logic
  - `initialize_directories()`: Setup folder structure
  - `check_qdrant_status()`: Query vector DB metadata
  - `run_ingestion()`: Ingest policies → Qdrant
  - `clean_and_parse_json()`: Parse LLM JSON output
  - `render_custom_css()`: Premium SaaS styling
  - Streamlit UI and compliance check flow

- **`requirement.txt`**: Python dependencies
  - streamlit, llama-index-core, llama-index-llms-google-genai
  - llama-index-embeddings-google-genai, llama-index-vector-stores-qdrant
  - qdrant-client, python-dotenv, pypdf

- **`start_app.bat`**: Windows startup script

- **`.env`**: Google API key (must be configured)

### Folders
- **`./policies/`**: User policy documents (TXT, PDF, MD)
- **`./qdrant_db/`**: Local vector database
- **`./qdrant_storage/`**: Alternative vector storage location

---

## How to Run

### Prerequisites
- Python 3.9+
- Google Gemini API key (free at https://aistudio.google.com/app/apikey)

### Setup Steps
```bash
# 1. Clone and navigate
cd ai-compliance-monitor

# 2. Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# 3. Install dependencies
pip install -r requirement.txt

# 4. Configure API key
cp .env.example .env
# Edit .env and paste your Google API key

# 5. Run app
streamlit run ai_studio_code.py
```

**Or use batch file**: `start_app.bat` (Windows)

---

## Current Features

### ✅ Implemented
- Policy document ingestion from local folder
- Semantic search using Qdrant + Gemini embeddings
- AI-powered compliance analysis with structured output
- Beautiful Streamlit UI with glassmorphic design
- Status badges (COMPLIANT/NON_COMPLIANT)
- Evidence chunk display (showing what was matched)
- Sample policies pre-loaded for testing
- Mock regulation example

### ❌ Not Yet Implemented
- **Audit History Tracker** (Phase 2 in progress)
  - SQLite database for storing past audit results
  - Dashboard to review previous checks
  - Filter by status (compliant/non-compliant)
  - Track compliance drift over time

---

## Phase 2: Planned Enhancement - Audit History Tracker

### Goal
Enable compliance teams to:
- Save every compliance check result
- Review historical audit data
- Track policy changes and compliance trends
- Provide compliance records for audits

### Technical Approach
- **Database**: SQLite (`audit_history.db`)
- **Schema Fields**:
  - Timestamp (date/time of audit)
  - Regulation text (or summary)
  - Compliance status (COMPLIANT/NON_COMPLIANT)
  - Conflicting policy text
  - AI reasoning
  - Recommended action
  - Model used (Gemini version)
  - Vector count (# of chunks retrieved)

- **UI Components**:
  - New dashboard tab showing audit history
  - Filtering by date range, status, policy area
  - Export/download audit reports
  - Trend visualization (compliance over time)

---

## Areas for Improvement & Enhancement Ideas

### Priority 1 (Recommended)
1. **Audit History Tracker** ⭐
   - Save results to SQLite
   - Dashboard with filters
   - Trend analytics
   
2. **Document Management UI**
   - Upload policies directly in app (not just file folder)
   - Policy versioning
   - Policy expiration/review dates

3. **Batch Compliance Checks**
   - Upload multiple regulations
   - Run checks in parallel
   - Generate summary report

### Priority 2 (Nice to Have)
4. **PDF/Report Export**
   - Export audit as PDF
   - Include charts and compliance score
   
5. **Policy Search Dashboard**
   - Search stored policies
   - View which chunks match a regulation
   - Preview policy content

6. **Model Comparison**
   - Run same regulation through multiple LLMs
   - Compare results for confidence
   
7. **Compliance Analytics**
   - % compliance over time
   - Identify high-risk policy areas
   - Auto-recommend which policies need updates

### Priority 3 (Nice to Have)
8. **User Roles & Permissions**
   - Different access levels (legal, compliance, executive)
   - Audit logs for who changed what

9. **Integration APIs**
   - REST API for external systems
   - Webhook notifications for new regulations

10. **Advanced Chunking**
    - Configurable chunk size/overlap
    - Custom chunking strategies
    - Metadata tagging (policy type, department, etc.)

---

## Configuration & Customization

### Environment Variables (.env)
```
GOOGLE_API_KEY=your_actual_key_here
```

### Models (in code)
- Embedding model: `gemini-embedding-2` (768-dim)
- LLM model: `gemini-2.5-flash` (cost-optimized)
- Temperature: 0 (deterministic JSON output)
- Max tokens: 2048

### Adjustable Parameters
- Chunk size: Currently 512 tokens
- Chunk overlap: Currently 64 tokens
- Retrieved chunks per query: Currently top-4
- Qdrant collection name: `policies`
- Policies directory: `./policies`

---

## Known Limitations

1. **No Audit History** - Results not saved between sessions
2. **Single LLM** - Only Gemini, no model comparison
3. **No Multi-user** - Single user, no auth/permissions
4. **Limited Doc Types** - TXT/PDF/MD only (no CSV, HTML, etc.)
5. **Local DB Only** - No cloud sync or backup
6. **No Batch Processing** - One regulation at a time
7. **Qdrant Local** - Not scalable to production (no cloud option)
8. **Fixed Prompt** - Cannot customize compliance check criteria

---

## Testing

### Sample Use Case
1. Click "⚙️ Build Index" in sidebar
2. Wait for ingestion to complete
3. Use pre-loaded mock regulation: "Digital Privacy Act of 2026"
4. Click "🔍 Run Compliance Check"
5. View results: Should show `🚨 NON_COMPLIANT` (data retention conflict)
6. Review conflicting text and recommendations

### Expected Output
```json
{
  "status": "NON_COMPLIANT",
  "conflicting_text": "We retain customer personal data... for a period of up to 5 years",
  "reason": "Company policy allows 5-year retention and 12-month archiving...",
  "recommended_action": "Update data retention policy to comply with 30-day deletion requirement"
}
```

---

## Development Notes

- **Code Style**: Python with Google Gemini SDK
- **UI Framework**: Streamlit (reactive, no JavaScript)
- **Data Persistence**: Qdrant local storage
- **Error Handling**: Basic try-catch, can be improved
- **Logging**: Minimal, consider adding audit logs
- **Testing**: Manual UI testing only (no unit tests)

---

## Next Steps (For Any AI Assistant)

1. Implement Audit History Tracker (Phase 2)
2. Add document upload UI
3. Build compliance dashboard with filters
4. Add export/report generation
5. Implement batch processing
6. Add configuration UI for models/parameters
7. Add error handling and validation
8. Write unit tests
9. Optimize chunking strategy
10. Consider cloud deployment option

---

## Contact & Documentation
- **Sidharth** (Project Supervisor)
- **Roll Numbers**: Vansh - 2025a6r057, Suchitra - 2025a6r052
- **Course**: CSE AI&ML
- **See also**: PROJECT_PLAN.md, README.md

---

*Generated: 2026-09-02 | Use this overview to brief any AI assistant on improvements*
