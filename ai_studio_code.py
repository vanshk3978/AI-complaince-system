import os
import re
import json
import html
import time
import urllib.request
from datetime import datetime
import streamlit as st
import qdrant_client
from dotenv import load_dotenv
import audit_db
import pypdf

# LlamaIndex Core & Local AI imports
from llama_index.core import (
    Settings,
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    PromptTemplate
)
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore

# Load environment variables
load_dotenv()

# --- System & Local AI Configuration Defaults ---
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_LLM_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

POLICIES_DIR = "./policies"
QDRANT_DB_PATH = os.getenv("QDRANT_PATH", "./qdrant_db")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "policies")
INDEX_METADATA_FILE = os.path.join(QDRANT_DB_PATH, "index_metadata.json")

# --- Performance Tuning Constants ---
# Keep model loaded for 30 min in VRAM, eliminating 3-5s cold-load delays.
OLLAMA_KEEP_ALIVE = "30m"
# Cap output at 450 tokens: ample for a complete JSON compliance audit
# while preventing excessive or runaway generation latency.
OLLAMA_MAX_TOKENS = 450

# --- Premium Default Content for Demo Instantiation ---
DEFAULT_POLICY_CONTENT = """Global Data Retention and Marketing Policy
Effective Date: January 1, 2024

1. Customer Data Retention
We retain customer personal data, including contact information and transaction histories, for a period of up to 5 years after the termination of their account. This is to ensure business continuity, fraud prevention, and financial reporting compliance.

2. Data Deletion Protocol
Upon a customer's request to delete their account, their data will be soft-deleted and archived for 12 months in our secondary database backup before permanent purging. Only executive-level engineering staff have access to archive servers.

3. Marketing Contact Policy
We may use customer email addresses for newsletter and promotional purposes indefinitely unless the customer actively opts out by contacting support.
"""

DEFAULT_MOCK_REGULATION = """Digital Privacy Act of 2026 (Mock Regulation)
Section 4.1: Right to Be Forgotten
All businesses operating within this jurisdiction must completely and permanently delete all personal data of a user within 30 days of receiving a deletion request. Soft-deleting or archiving user personal data beyond 30 days is strictly prohibited and subject to civil penalties.

Section 4.2: Marketing Consent
Active opt-in consent is required before using consumer contact details for marketing purposes. Pre-checked boxes or assuming consent until active opt-out are declared non-compliant."""


# --- Core Backend, Metadata & Health Check Functions ---

def initialize_directories():
    """Verify and initialize workspace directories with a default policy file and audit DB."""
    os.makedirs(POLICIES_DIR, exist_ok=True)
    os.makedirs(QDRANT_DB_PATH, exist_ok=True)
    if not os.listdir(POLICIES_DIR):
        default_file = os.path.join(POLICIES_DIR, "data_retention_policy.txt")
        with open(default_file, "w", encoding="utf-8") as f:
            f.write(DEFAULT_POLICY_CONTENT)
    try:
        audit_db.init_audit_db()
        audit_db.seed_mock_history_if_empty()
    except Exception as e:
        print(f"[WARN] Failed to initialize audit database: {e}")

def sanitize_filename(filename: str) -> str:
    """Sanitize uploaded filename to prevent directory traversal and filesystem attacks."""
    basename = os.path.basename(filename)
    safe_name = re.sub(r'[^a-zA-Z0-9_\-\.]', '_', basename)
    safe_name = safe_name.lstrip('.')
    return safe_name or "uploaded_document.txt"

def format_file_size(size_bytes: int) -> str:
    """Format byte size into human-readable KB, MB, or GB."""
    if size_bytes >= 1024 * 1024 * 1024:
        return f"{round(size_bytes / (1024 * 1024 * 1024), 2)} GB"
    elif size_bytes >= 1024 * 1024:
        return f"{round(size_bytes / (1024 * 1024), 1)} MB"
    else:
        return f"{round(size_bytes / 1024, 1)} KB"

def extract_text_from_file(uploaded_file) -> str:
    """Extract plain text from an uploaded PDF, TXT, or MD file (or filesystem path)."""
    if isinstance(uploaded_file, str):
        fname = uploaded_file.lower()
        try:
            if fname.endswith(".pdf"):
                reader = pypdf.PdfReader(uploaded_file)
                extracted_pages = [p.extract_text().strip() for p in reader.pages if p.extract_text()]
                return "\n\n".join(extracted_pages) if extracted_pages else "[No readable text found in PDF]"
            else:
                with open(uploaded_file, "r", encoding="utf-8", errors="ignore") as f:
                    return f.read()
        except Exception as err:
            return f"[Error reading {uploaded_file}: {err}]"

    fname = getattr(uploaded_file, "name", "").lower()
    try:
        uploaded_file.seek(0)
        if fname.endswith(".pdf"):
            reader = pypdf.PdfReader(uploaded_file)
            extracted_pages = []
            for page in reader.pages:
                text = page.extract_text()
                if text and text.strip():
                    extracted_pages.append(text.strip())
            return "\n\n".join(extracted_pages) if extracted_pages else "[No readable text found in PDF. Note: Image-scanned PDFs require OCR.]"
        else:
            raw_bytes = uploaded_file.read()
            for enc in ("utf-8", "latin-1", "cp1252"):
                try:
                    return raw_bytes.decode(enc)
                except UnicodeDecodeError:
                    continue
            return raw_bytes.decode("utf-8", errors="ignore")
    except Exception as err:
        return f"[Error extracting text from {getattr(uploaded_file, 'name', 'file')}: {err}]"

def load_index_metadata() -> dict | None:
    """Read persistent index metadata file from local Qdrant directory."""
    if os.path.exists(INDEX_METADATA_FILE):
        try:
            with open(INDEX_METADATA_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None

def save_index_metadata(model_name: str, vector_dim: int, doc_count: int, documents: list[str]):
    """Persist index metadata containing model ID, vector dimensions, and indexed documents."""
    os.makedirs(QDRANT_DB_PATH, exist_ok=True)
    meta = {
        "collection_name": COLLECTION_NAME,
        "embedding_model": model_name,
        "vector_dim": vector_dim,
        "index_version": "1.0",
        "indexed_at": datetime.now().isoformat(),
        "document_count": doc_count,
        "documents": documents
    }
    with open(INDEX_METADATA_FILE, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

@st.cache_data(ttl=30, show_spinner=False)
def check_ollama_status(base_url: str, model_name: str) -> tuple[bool, bool, list[str]]:
    """Check if Ollama local server is reachable and if requested model is available.
    
    Cached for 30 seconds to avoid an HTTP round-trip on every Streamlit widget rerun.
    """
    try:
        url = f"{base_url.rstrip('/')}/api/tags"
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode('utf-8'))
            models = [m.get("name", "") for m in data.get("models", [])]
            # Match exact model name or model name without tag
            model_installed = any(
                model_name.lower() == m.lower() or 
                model_name.lower() == m.split(":")[0].lower() or
                m.lower().startswith(model_name.lower())
                for m in models
            )
            return True, model_installed, models
    except Exception:
        return False, False, []

@st.cache_resource
def get_qdrant_client() -> qdrant_client.QdrantClient:
    """Return a singleton QdrantClient instance to avoid file lock contention on local storage."""
    return qdrant_client.QdrantClient(path=QDRANT_DB_PATH)

@st.cache_data(ttl=10, show_spinner=False)
def check_qdrant_status() -> tuple[int, int | None]:
    """Read local Qdrant metadata and determine count of loaded vector points and vector dimension.
    
    Cached for 10 seconds to avoid a DB read on every Streamlit widget rerun.
    """
    try:
        client = get_qdrant_client()
        collection_info = client.get_collection(collection_name=COLLECTION_NAME)
        points_count = collection_info.points_count
        
        # Determine vector size if available
        vector_size = None
        if hasattr(collection_info.config, 'params') and hasattr(collection_info.config.params, 'vectors'):
            vectors_param = collection_info.config.params.vectors
            if hasattr(vectors_param, 'size'):
                vector_size = vectors_param.size
            elif isinstance(vectors_param, dict) and 'size' in vectors_param:
                vector_size = vectors_param['size']
        return points_count, vector_size
    except Exception:
        return 0, None

@st.cache_resource(show_spinner=False)
def validate_and_load_embedding_model(model_name: str) -> tuple[HuggingFaceEmbedding | None, int | None, str | None]:
    """Load the configured embedding model, verify vector generation, and cache the instance."""
    try:
        embed_model = HuggingFaceEmbedding(model_name=model_name)
        test_vec = embed_model.get_text_embedding("Compliance health check probe")
        if not test_vec or not isinstance(test_vec, list) or not all(isinstance(x, (float, int)) for x in test_vec):
            return None, None, "Embedding model produced empty or non-numeric output."
        return embed_model, len(test_vec), None
    except Exception as err:
        return None, None, str(err)

def check_index_compatibility(selected_embed_model: str, expected_dim: int | None) -> tuple[bool, str, dict | None]:
    """Verify that the selected embedding model and vector dimension align with the stored index."""
    points_count, vector_size = check_qdrant_status()
    if points_count == 0:
        return False, "Qdrant index is empty. Please click 'Rebuild Vector Index' to index policy files.", None

    meta = load_index_metadata()
    if meta is None:
        if vector_size is not None and expected_dim is not None and vector_size != expected_dim:
            return False, f"Vector dimension mismatch: Index has {vector_size}-dim vectors, but selected embedding model produces {expected_dim}-dim vectors. Rebuilding the vector index is required.", None
        return True, "Index active (legacy metadata)", None

    indexed_model = meta.get("embedding_model")
    indexed_dim = meta.get("vector_dim")

    if indexed_model and indexed_model.lower() != selected_embed_model.lower():
        return False, f"Embedding model mismatch: Index was built with '{indexed_model}', but current model is '{selected_embed_model}'. Rebuild the vector index to align semantic space.", meta

    if expected_dim is not None and indexed_dim is not None and indexed_dim != expected_dim:
        return False, f"Vector dimension mismatch: Index dimension ({indexed_dim}) != Embedding dimension ({expected_dim}). Rebuilding the vector index is required.", meta

    return True, "Index compatible and active", meta

def clean_and_parse_json(text_response: str) -> dict:
    """Helper method to isolate, clean, and validate JSON returned by local LLMs."""
    if not text_response or not text_response.strip():
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "reason": "Model returned an empty response.",
            "findings": [],
            "recommended_action": "None",
            "limitations": "Model response could not be parsed."
        }

    cleaned = text_response.strip()

    # Strip <think>...</think> blocks from reasoning models (e.g. Qwen 3)
    if "<think>" in cleaned:
        if "</think>" in cleaned:
            cleaned = cleaned.split("</think>")[-1].strip()
        else:
            cleaned = cleaned.split("<think>")[0].strip()

    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    # Isolate JSON object bounds if surrounded by extra text
    start_idx = cleaned.find("{")
    end_idx = cleaned.rfind("}")
    if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
        cleaned = cleaned[start_idx:end_idx + 1]

    try:
        data = json.loads(cleaned)
    except Exception as err:
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "reason": f"Model output could not be parsed as valid JSON: {err}",
            "findings": [],
            "recommended_action": "Review raw model output.",
            "limitations": "Parse error occurred.",
            "raw_output": text_response
        }

    # Normalize status field
    status = str(data.get("status", "")).strip().upper()
    if "NON_COMPLIANT" in status or "NON-COMPLIANT" in status:
        data["status"] = "NON_COMPLIANT"
    elif "COMPLIANT" in status:
        data["status"] = "COMPLIANT"
    elif "INSUFFICIENT" in status:
        data["status"] = "INSUFFICIENT_EVIDENCE"
    else:
        data["status"] = "INSUFFICIENT_EVIDENCE"

    # Normalize findings list
    findings = data.get("findings")
    if not isinstance(findings, list):
        findings = []
        if "conflicting_text" in data or "reason" in data:
            findings.append({
                "source_document": "Internal Policy Context",
                "exact_quotation": data.get("conflicting_text", "None"),
                "regulatory_provision": "Regulatory Constraint",
                "discrepancy": data.get("reason", "N/A"),
                "recommended_action": data.get("recommended_action", "None"),
                "confidence_assessment": "Standard automated analysis"
            })
    data["findings"] = findings

    if "reason" not in data:
        data["reason"] = "Compliance audit analysis complete."
    if "recommended_action" not in data:
        data["recommended_action"] = "None"
    if "limitations" not in data:
        data["limitations"] = "Automated compliance screening; requires legal counsel verification."

    return data

def verify_finding_evidence(findings: list[dict], retrieved_nodes: list) -> list[dict]:
    """Verify whether quoted text in findings actually exists in the retrieved evidence chunks."""
    all_evidence_text = " ".join([node.get_content().lower() for node in retrieved_nodes])
    norm_evidence = " ".join(all_evidence_text.split())

    verified_findings = []
    for f in findings:
        f_copy = dict(f)
        quote = f.get("exact_quotation", "") or f.get("conflicting_text", "")
        if not quote or str(quote).strip().lower() in ("none", "n/a", "no conflict", ""):
            f_copy["is_verified"] = True
            f_copy["verification_note"] = "No specific violation quotation cited."
        else:
            norm_quote = " ".join(str(quote).lower().split())
            if norm_quote in norm_evidence:
                f_copy["is_verified"] = True
                f_copy["verification_note"] = "Verified in retrieved source policy context."
            else:
                sub_probe = norm_quote[:35] if len(norm_quote) >= 35 else norm_quote
                if sub_probe and sub_probe in norm_evidence:
                    f_copy["is_verified"] = True
                    f_copy["verification_note"] = "Partially verified in retrieved policy context."
                else:
                    f_copy["is_verified"] = False
                    f_copy["verification_note"] = "⚠️ UNVERIFIED: Cited phrasing was not found in retrieved policy evidence chunks."
        verified_findings.append(f_copy)
    return verified_findings

def safe_reset_collection(client, collection_name: str):
    """Safely release Windows SQLite file handles and reset collection."""
    if hasattr(client, "_client") and hasattr(client._client, "collections"):
        coll = client._client.collections.get(collection_name)
        if coll is not None:
            if hasattr(coll, "close"):
                try:
                    coll.close()
                except Exception:
                    pass
            client._client.collections.pop(collection_name, None)
    try:
        client.delete_collection(collection_name=collection_name)
    except Exception:
        pass

    coll_dir = os.path.join(QDRANT_DB_PATH, "collection", collection_name)
    if os.path.exists(coll_dir):
        import shutil
        try:
            shutil.rmtree(coll_dir, ignore_errors=True)
        except Exception:
            pass

def run_ingestion(embedding_model_name: str, llm_model_name: str, base_url: str) -> tuple[int, list[str]]:
    """Safely validate files, embed text locally, and save vectors to Qdrant without destroying active index on failure."""
    # 1. Validate files in policies directory
    if not os.path.exists(POLICIES_DIR):
        raise ValueError(f"Policies directory '{POLICIES_DIR}' does not exist.")
    
    candidate_files = [f for f in os.listdir(POLICIES_DIR) if f.lower().endswith(('.txt', '.md', '.pdf'))]
    valid_files = []
    for f in candidate_files:
        fp = os.path.join(POLICIES_DIR, f)
        if os.path.isfile(fp) and os.path.getsize(fp) > 0:
            valid_files.append(f)

    if not valid_files:
        raise ValueError("The policies directory contains no valid, readable .txt, .md, or .pdf files.")

    # 2. Validate embedding model before modifying any database
    embed_model, vec_dim, err = validate_and_load_embedding_model(embedding_model_name)
    if err or embed_model is None:
        raise ValueError(f"Embedding model initialization failed: {err}")

    llm = get_ollama_llm(llm_model_name, base_url)

    Settings.embed_model = embed_model
    Settings.llm = llm

    # 3. Read files safely
    reader = SimpleDirectoryReader(POLICIES_DIR, required_exts=[".txt", ".md", ".pdf"])
    documents = reader.load_data()

    if not documents:
        raise ValueError("No extractable text found in policy documents.")

    client = get_qdrant_client()

    # 4. Safely reset and populate collection
    safe_reset_collection(client, COLLECTION_NAME)

    vector_store = QdrantVectorStore(client=client, collection_name=COLLECTION_NAME)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=True
    )

    # 5. Save persistent index metadata
    save_index_metadata(embedding_model_name, vec_dim or 384, len(valid_files), valid_files)

    return len(documents), valid_files


# --- Cached AI Model & Query Engine Getters ---

@st.cache_resource(show_spinner=False)
def get_ollama_llm(model_name: str, base_url: str) -> Ollama:
    """Return a cached Ollama LLM instance configured for maximum throughput.
    
    Optimizations applied:
    - json_mode=True: Enforces grammar-constrained JSON output directly in Ollama,
      bypassing chat rambles and skipping unneeded token emissions.
    - thinking=False: Suppresses internal reasoning <think> chains (saving ~15s of generation).
    - context_window=2048 & num_ctx=2048: Halves KV cache footprint from 4096,
      substantially accelerating prompt prefill.
    - num_predict=OLLAMA_MAX_TOKENS (450): Caps output to what the compliance schema needs.
    - temperature=0.0: Greedy deterministic token selection (fastest decoding).
    - keep_alive='30m': Keeps the active model warm in GPU VRAM across queries.
    """
    return Ollama(
        model=model_name,
        base_url=base_url,
        request_timeout=120.0,
        context_window=2048,
        keep_alive=OLLAMA_KEEP_ALIVE,
        json_mode=True,
        thinking=False,
        additional_kwargs={
            "num_ctx": 2048,
            "temperature": 0.0,
            "num_predict": OLLAMA_MAX_TOKENS,
            "top_k": 20,
            "top_p": 0.9,
        }
    )


@st.cache_resource(show_spinner=False)
def get_compliance_query_engine(
    embed_model_name: str,
    collection_name: str,
    llm_model_name: str,
    base_url: str,
    similarity_top_k: int | None = None,
):
    """Build and cache a LlamaIndex query engine for compliance analysis.
    
    When similarity_top_k is None or <= 0, dynamically retrieves ALL indexed policy points
    so the LLM evaluates the entire internal policy corpus without truncation.
    """
    embed_model, _, err = validate_and_load_embedding_model(embed_model_name)
    if err or embed_model is None:
        raise ValueError(f"Embedding model failed: {err}")

    llm = get_ollama_llm(llm_model_name, base_url)

    Settings.embed_model = embed_model
    Settings.llm = llm

    client = get_qdrant_client()
    vector_store = QdrantVectorStore(client=client, collection_name=collection_name)
    index = VectorStoreIndex.from_vector_store(vector_store=vector_store)

    points_count, _ = check_qdrant_status()
    # When searching all, retrieve every point stored in the collection
    effective_k = similarity_top_k if (similarity_top_k and similarity_top_k > 0) else max(points_count, 100)

    query_engine = index.as_query_engine(
        similarity_top_k=effective_k,
        response_mode=ResponseMode.SIMPLE_SUMMARIZE,
    )
    return query_engine


# --- Custom Premium B2B CSS Stylesheet ---

def sync_theme_bridge():
    """Inject a lightweight real-time theme synchronizer into the page.
    
    Observes Streamlit's computed theme (Light vs Dark) and binds the active
    theme to [data-theme] on .stApp and <html> so all CSS tokens and components
    switch dynamically whether the user toggles 'Light', 'Dark', or 'System'.
    """
    st.html(
        """
        <script>
        (function() {
            function updateActiveTheme() {
                try {
                    const app = document.querySelector('.stApp');
                    if (!app) return;

                    let theme = 'dark';
                    const cs = window.getComputedStyle(app);

                    // Check colorScheme property first
                    if (cs.colorScheme === 'light') {
                        theme = 'light';
                    } else if (cs.colorScheme === 'dark') {
                        theme = 'dark';
                    } else {
                        // Fallback: examine background color brightness
                        const bg = cs.backgroundColor || '';
                        const rgb = bg.match(/\\d+/g);
                        if (rgb && rgb.length >= 3) {
                            const brightness = (parseInt(rgb[0])*299 + parseInt(rgb[1])*587 + parseInt(rgb[2])*114) / 1000;
                            theme = brightness > 128 ? 'light' : 'dark';
                        }
                    }

                    if (document.documentElement.getAttribute('data-theme') !== theme) {
                        document.documentElement.setAttribute('data-theme', theme);
                    }
                    if (app.getAttribute('data-theme') !== theme) {
                        app.setAttribute('data-theme', theme);
                    }
                } catch(e) {}
            }

            updateActiveTheme();

            // Observe menu clicks to update immediately on user toggle
            document.addEventListener('click', () => {
                setTimeout(updateActiveTheme, 50);
                setTimeout(updateActiveTheme, 200);
            });

            // Fast polling interval ensures 100% synchronization on all reruns
            if (!window.__stThemeSyncActive) {
                window.__stThemeSyncActive = true;
                setInterval(updateActiveTheme, 200);
            }
        })();
        </script>
        """,
        unsafe_allow_javascript=True
    )


def render_custom_css():
    """Inject glassmorphism layers, typography, gradient backgrounds, and SaaS assets that seamlessly adapt to both Light and Dark themes."""
    st.markdown(
        """
        <style>
        /* Base Variables (Default Dark Mode) */
        :root {
            --bg-main: #0b101b;
            --bg-gradient: radial-gradient(circle at 10% 10%, #0d1527 0%, #05070d 100%);
            --bg-sidebar: #050811;
            --text-primary: #f8fafc;
            --text-secondary: #cbd5e1;
            --text-muted: #94a3b8;
            --card-bg: rgba(15, 23, 42, 0.55);
            --card-border: rgba(255, 255, 255, 0.08);
            --card-shadow: 0 10px 40px -10px rgba(0, 0, 0, 0.5);
            --input-bg: rgba(10, 15, 30, 0.6);
            --input-border: rgba(255, 255, 255, 0.12);
            --input-text: #f1f5f9;
            --hr-border: rgba(255, 255, 255, 0.08);
            --title-gradient: linear-gradient(135deg, #ffffff 30%, #a5b4fc 100%);
            --metric-val-color: #a5b4fc;
        }

        /* Light Mode Tokens (Active when Light button selected or OS Light) */
        [data-theme="light"],
        html[data-theme="light"] body,
        .stApp[data-theme="light"] {
            --bg-main: #f8fafc;
            --bg-gradient: linear-gradient(135deg, #f8fafc 0%, #edf2f7 50%, #e2e8f0 100%);
            --bg-sidebar: #ffffff;
            --text-primary: #0f172a;
            --text-secondary: #334155;
            --text-muted: #64748b;
            --card-bg: #ffffff;
            --card-border: rgba(203, 213, 225, 0.85);
            --card-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.06), 0 4px 6px -2px rgba(0, 0, 0, 0.03);
            --input-bg: #ffffff;
            --input-border: #cbd5e1;
            --input-text: #0f172a;
            --hr-border: rgba(0, 0, 0, 0.08);
            --title-gradient: linear-gradient(135deg, #0f172a 30%, #4338ca 100%);
            --metric-val-color: #4338ca;
        }

        /* Dark Mode Tokens (Active when Dark button selected or OS Dark) */
        [data-theme="dark"],
        html[data-theme="dark"] body,
        .stApp[data-theme="dark"] {
            --bg-main: #0b101b;
            --bg-gradient: radial-gradient(circle at 10% 10%, #0d1527 0%, #05070d 100%);
            --bg-sidebar: #050811;
            --text-primary: #f8fafc;
            --text-secondary: #cbd5e1;
            --text-muted: #94a3b8;
            --card-bg: rgba(15, 23, 42, 0.55);
            --card-border: rgba(255, 255, 255, 0.08);
            --card-shadow: 0 10px 40px -10px rgba(0, 0, 0, 0.5);
            --input-bg: rgba(10, 15, 30, 0.6);
            --input-border: rgba(255, 255, 255, 0.12);
            --input-text: #f1f5f9;
            --hr-border: rgba(255, 255, 255, 0.08);
            --title-gradient: linear-gradient(135deg, #ffffff 30%, #a5b4fc 100%);
            --metric-val-color: #a5b4fc;
        }

        /* Top-level background and typography */
        html, body, [data-testid="stAppViewContainer"], .stApp {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif !important;
            background: var(--bg-gradient) !important;
            color: var(--text-primary) !important;
            transition: background 0.25s ease, color 0.25s ease;
        }

        /* Top Title Gradient typography */
        .saas-title {
            background: var(--title-gradient);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
            font-size: 38px;
            letter-spacing: -0.03em;
            margin-bottom: 5px;
        }
        
        .saas-subtitle {
            font-size: 16px;
            color: var(--text-muted);
            font-weight: 400;
            margin-bottom: 25px;
        }

        /* Adaptive Section Headings & Dividers */
        .theme-heading-h2 {
            color: var(--text-primary) !important;
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
            font-weight: 700;
            margin-bottom: 10px;
        }

        .theme-heading-h3 {
            color: var(--text-primary) !important;
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
            font-size: 16px;
            font-weight: 700;
            margin-bottom: 5px;
        }

        .theme-subtext {
            color: var(--text-muted) !important;
            font-size: 13px !important;
            margin-bottom: 15px !important;
        }

        .theme-divider {
            border: none !important;
            border-top: 1px solid var(--hr-border) !important;
            margin: 15px 0 !important;
        }

        /* Premium Glassmorphic Card Wrappers */
        .compliance-card {
            background: var(--card-bg);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid var(--card-border);
            border-radius: 16px;
            padding: 24px;
            margin-bottom: 24px;
            box-shadow: var(--card-shadow);
            color: var(--text-primary);
            transition: all 0.25s ease;
        }

        /* Official Authority Badges */
        .badge-compliant {
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.35);
            color: #10b981;
            border-radius: 20px;
            padding: 6px 14px;
            font-weight: 700;
            font-size: 12px;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }

        .badge-non-compliant {
            background: rgba(239, 68, 68, 0.12);
            border: 1px solid rgba(239, 68, 68, 0.35);
            color: #ef4444;
            border-radius: 20px;
            padding: 6px 14px;
            font-weight: 700;
            font-size: 12px;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }

        .badge-insufficient {
            background: rgba(245, 158, 11, 0.12);
            border: 1px solid rgba(245, 158, 11, 0.35);
            color: #f59e0b;
            border-radius: 20px;
            padding: 6px 14px;
            font-weight: 700;
            font-size: 12px;
            letter-spacing: 0.05em;
            text-transform: uppercase;
        }

        /* Interactive Buttons */
        div.stButton > button {
            background: linear-gradient(135deg, #4f46e5 0%, #3b82f6 100%) !important;
            color: #ffffff !important;
            border: none !important;
            border-radius: 10px !important;
            padding: 12px 28px !important;
            font-weight: 600 !important;
            font-size: 15px !important;
            letter-spacing: -0.01em !important;
            box-shadow: 0 4px 20px 0 rgba(79, 70, 229, 0.3) !important;
            transition: all 0.25s cubic-bezier(0.16, 1, 0.3, 1) !important;
            width: 100% !important;
        }

        div.stButton > button:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 8px 25px 0 rgba(79, 70, 229, 0.45) !important;
            background: linear-gradient(135deg, #6366f1 0%, #4f46e5 100%) !important;
        }

        /* Persistent Sidebar Styles */
        [data-testid="stSidebar"] {
            background-color: var(--bg-sidebar) !important;
            border-right: 1px solid var(--card-border) !important;
            transition: background-color 0.25s ease;
        }

        [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
            font-weight: 700;
            color: var(--text-primary) !important;
        }

        /* Form Inputs & Textareas */
        textarea, input {
            background-color: var(--input-bg) !important;
            border: 1px solid var(--input-border) !important;
            color: var(--input-text) !important;
            border-radius: 10px !important;
            font-size: 14px !important;
            transition: all 0.25s ease !important;
        }

        textarea:focus, input:focus {
            border-color: #6366f1 !important;
            box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.25) !important;
        }

        /* Metric design */
        .metric-container {
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 12px;
            padding: 16px;
            text-align: center;
            margin-top: 15px;
            box-shadow: var(--card-shadow);
            transition: all 0.25s ease;
        }
        .metric-val {
            font-size: 26px;
            font-weight: 800;
            color: var(--metric-val-color);
        }
        .metric-lbl {
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: var(--text-muted);
            margin-top: 5px;
        }
        
        /* Modern Sidebar Badge list */
        .file-badge {
            background-color: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 6px;
            padding: 6px 10px;
            font-size: 12px;
            color: var(--text-secondary);
            margin-bottom: 6px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            box-shadow: var(--card-shadow);
        }

        /* Status Check List Items */
        .status-item-ok {
            color: #10b981;
            font-size: 12px;
            margin-bottom: 4px;
            font-weight: 500;
        }
        .status-item-warn {
            color: #f59e0b;
            font-size: 12px;
            margin-bottom: 4px;
            font-weight: 500;
        }
        .status-item-err {
            color: #ef4444;
            font-size: 12px;
            margin-bottom: 4px;
            font-weight: 500;
        }
        </style>
        """,
        unsafe_allow_html=True
    )


# --- UI Execution Wrapper ---

def render_compliance_report(
    structured_res: dict,
    verified_findings: list[dict],
    selected_llm: str,
    selected_embed: str,
    active_embed_dim: int | None
):
    """Render the compliance audit findings cleanly using native Streamlit components.
    
    Avoids raw HTML injection or Markdown code-block indentation errors.
    """
    status = structured_res.get("status", "INSUFFICIENT_EVIDENCE")

    with st.container(border=True):
        st.subheader("Audit Verdict")
        if status == "NON_COMPLIANT":
            st.error("⚠️ Audit Verdict: NON-COMPLIANT")
        elif status == "COMPLIANT":
            st.success("✅ Audit Verdict: COMPLIANT")
        else:
            st.warning("⚠️ Audit Verdict: INSUFFICIENT EVIDENCE")

        st.divider()

        st.markdown("#### Executive Summary")
        st.write(structured_res.get("reason", "N/A"))

        st.divider()

        st.markdown("#### Detailed Findings & Citations")
        if not verified_findings:
            st.info(structured_res.get("reason", "No specific policy discrepancy findings identified."))
        else:
            for idx, finding in enumerate(verified_findings):
                with st.container(border=True):
                    prov = finding.get("regulatory_provision", "Regulatory Requirement")
                    src_doc = finding.get("source_document", "Internal Policy Context")
                    st.markdown(f"**Finding #{idx+1}: {prov}** `({src_doc})`")

                    is_verified = finding.get("is_verified", True)
                    ver_note = finding.get("verification_note", "")
                    if is_verified:
                        st.caption(f"✓ Evidence Status: {ver_note}")
                    else:
                        st.warning(f"⚠️ Evidence Status: {ver_note}")

                    quote = finding.get("exact_quotation") or finding.get("conflicting_text") or "None"
                    st.markdown("**Flagged Policy Text:**")
                    if str(quote).strip().lower() not in ("none", "n/a", ""):
                        st.info(f"\"{quote}\"")
                    else:
                        st.caption("No specific conflicting text cited.")

                    disc = finding.get("discrepancy") or finding.get("reason") or "N/A"
                    st.markdown("**Discrepancy Analysis:**")
                    st.write(disc)

                    rec = finding.get("recommended_action") or "None"
                    st.markdown("**Remediation:**")
                    st.write(rec)

                    if finding.get("confidence_assessment"):
                        st.caption(f"Assessment: {finding.get('confidence_assessment')}")

        st.divider()

        st.markdown("#### Overall Remediation Prescription")
        st.info(structured_res.get("recommended_action", "None"))

        st.divider()

        dim_str = f"{active_embed_dim}-dim" if active_embed_dim else "N/A"
        st.caption(f"ENGINE: {selected_llm} | EMBEDDING: {selected_embed} ({dim_str})")
        st.caption(f"⚖️ Legal Notice: {structured_res.get('limitations', 'Automated compliance screening; requires legal counsel review.')}")



# --- Phase 2: Audit History, Health Score & Policy Drift Components ---

DRIFT_PRESETS = {
    "Digital Privacy Act 2026 (30-Day Erasure)": {
        "title": "Digital Privacy Act 2026 - Right to Be Forgotten",
        "category": "Data Protection & Privacy",
        "severity": "CRITICAL",
        "description": "Requires permanent deletion within 30 days of request. Strictly forbids 12-month soft-delete archives.",
        "text": """Digital Privacy Act of 2026 (Mock Regulation)
Section 4.1: Right to Be Forgotten
All businesses operating within this jurisdiction must completely and permanently delete all personal data of a user within 30 days of receiving a deletion request. Soft-deleting or archiving user personal data beyond 30 days is strictly prohibited and subject to civil penalties.

Section 4.2: Marketing Consent
Active opt-in consent is required before using consumer contact details for marketing purposes. Pre-checked boxes or assuming consent until active opt-out are declared non-compliant."""
    },
    "EU AI Act 2026 (Algorithmic Risk Governance)": {
        "title": "EU AI Act 2026 - High-Risk AI System Audits",
        "category": "Artificial Intelligence Governance",
        "severity": "HIGH",
        "description": "Mandates automated bias audits, transparent model documentation, and continuous human-in-the-loop oversight for algorithmic decision models.",
        "text": """EU AI Act of 2026 - Article 14: Model Governance & Transparency
Organizations deploying machine learning or generative AI models must conduct bias testing, retain decision logs for a minimum of 24 months, and provide human-in-the-loop escalation paths for automated customer decisions."""
    },
    "NIST CSF 2.0 / ISO 27001 (Vendor MFA Mandate)": {
        "title": "NIST CSF 2.0 - Vendor Perimeter Multi-Factor Authentication",
        "category": "Cybersecurity & Vendor Risk",
        "severity": "MEDIUM",
        "description": "Requires multi-factor authentication (MFA) and annual SOC 2 Type II attestation for all third-party software and contractor accounts.",
        "text": """NIST Cybersecurity Framework 2.0 - Control PR.AC-03
All third-party vendors, suppliers, and external service providers with access to corporate environments must implement hardware or app-based multi-factor authentication (MFA) and submit annual third-party security audit certifications."""
    }
}


BATCH_REGULATION_SUITES = {
    "Digital Privacy & Consent Omnibus (2 Clauses)": [
        {
            "clause_title": "Section 4.1: Right to Be Forgotten",
            "text": """Digital Privacy Act of 2026 - Section 4.1: Right to Be Forgotten
All businesses operating within this jurisdiction must completely and permanently delete all personal data of a user within 30 days of receiving a deletion request. Soft-deleting or archiving user personal data beyond 30 days is strictly prohibited and subject to civil penalties."""
        },
        {
            "clause_title": "Section 4.2: Marketing Opt-in Mandate",
            "text": """Digital Privacy Act of 2026 - Section 4.2: Marketing Consent
Active opt-in consent is required before using consumer contact details for marketing purposes. Pre-checked boxes or assuming consent until active opt-out are declared non-compliant."""
        }
    ],
    "AI Governance & Transparency Directives (2 Clauses)": [
        {
            "clause_title": "Article 14: Model Governance & Bias Testing",
            "text": """EU AI Act of 2026 - Article 14: Model Governance & Transparency
Organizations deploying machine learning or generative AI models must conduct bias testing, retain decision logs for a minimum of 24 months, and provide human-in-the-loop escalation paths for automated customer decisions."""
        },
        {
            "clause_title": "Article 15: Automated Decision Transparency",
            "text": """EU AI Act of 2026 - Article 15: Explainability & Documentation
System architectures using autonomous predictive models must document model parameters and feature attribution reports for end-user consumer impact assessments."""
        }
    ],
    "Enterprise Cybersecurity & Supply Chain Mandates (2 Clauses)": [
        {
            "clause_title": "Control PR.AC-03: Supplier Multi-Factor Auth",
            "text": """NIST Cybersecurity Framework 2.0 - Control PR.AC-03
All third-party vendors, suppliers, and external service providers with access to corporate environments must implement hardware or app-based multi-factor authentication (MFA)."""
        },
        {
            "clause_title": "Control CC6.1: Annual SOC 2 Attestation",
            "text": """ISO/IEC 27001 / SOC 2 Control CC6.1: Third-Party Assurance
Enterprise organizations must require annual independent SOC 2 Type II or ISO 27001 audit certifications for all tier-1 software-as-a-service providers."""
        }
    ]
}


def render_batch_audit_view(
    selected_embed: str,
    selected_llm: str,
    ollama_url: str,
    active_embed_dim: int | None,
    indexed_points: int,
    can_run: bool
):
    st.markdown("<h3 class='theme-heading-h3'>📚 Batch Regulatory Clause Audit</h3>", unsafe_allow_html=True)
    st.markdown("<p class='theme-subtext'>Evaluate multi-clause statutory suites in a single batch against your complete indexed internal policies.</p>", unsafe_allow_html=True)

    suite_choice = st.selectbox(
        "Select Regulatory Suite Source",
        options=list(BATCH_REGULATION_SUITES.keys()) + [
            "📄 Upload Multiple Regulatory Documents (PDF / TXT / MD)",
            "✍️ Custom Multi-Clause Text Input (separated by '---')"
        ],
        key="batch_suite_choice"
    )

    if suite_choice in BATCH_REGULATION_SUITES:
        clauses = BATCH_REGULATION_SUITES[suite_choice]
        preview_text = "\n\n---\n\n".join([f"### {c['clause_title']}\n{c['text']}" for c in clauses])
        st.caption(f"Loaded **{len(clauses)}** statutory clauses in this suite:")
        st.text_area("Suite Preview", value=preview_text, height=140, disabled=True, key="batch_preview_box")
        eval_clauses = clauses
    elif suite_choice == "📄 Upload Multiple Regulatory Documents (PDF / TXT / MD)":
        batch_files = st.file_uploader(
            "Upload 2 or more Regulatory PDF/Text Documents",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key="batch_files_uploader",
            help="Upload multiple distinct regulations (e.g. 2 different PDFs) to evaluate each against the policy database"
        )
        if not batch_files:
            st.info("👆 Please upload 2 or more regulatory documents (.pdf, .txt, .md) to audit.")
            eval_clauses = []
        else:
            eval_clauses = []
            for bf in batch_files:
                txt = extract_text_from_file(bf)
                eval_clauses.append({
                    "clause_title": bf.name,
                    "text": txt
                })
            st.success(f"✓ Ready to audit {len(eval_clauses)} uploaded documents: {', '.join([f'`{bf.name}`' for bf in batch_files])}")
            with st.expander("👁️ View Extracted Document Texts", expanded=False):
                for c in eval_clauses:
                    st.markdown(f"**{c['clause_title']}**")
                    st.text_area(c['clause_title'], value=c['text'][:1000], height=80, disabled=True, key=f"prev_b_{c['clause_title']}")
    else:
        custom_batch_raw = st.text_area(
            "Enter Clauses Separated by '---':",
            value="Section 1: Data Deletion\nDelete user data in 30 days.\n\n---\n\nSection 2: Security\nEnforce MFA for all vendors.",
            height=160,
            key="custom_batch_input"
        )
        raw_parts = [p.strip() for p in custom_batch_raw.split("---") if p.strip()]
        eval_clauses = [{"clause_title": f"Clause #{i+1}", "text": p} for i, p in enumerate(raw_parts)]
        st.caption(f"Detected **{len(eval_clauses)}** custom clause(s).")

    if st.button("⚡ Run Full Batch Compliance Evaluation", type="primary" if can_run else "secondary", disabled=not can_run, key="btn_run_batch"):
        if not eval_clauses:
            st.error("No clauses provided for batch evaluation.")
            return

        batch_results = []
        progress_bar = st.progress(0.0, text="Initializing batch compliance pipeline...")
        _batch_start = time.perf_counter()

        qa_prompt_tmpl_str = (
            "Compare the REGULATION below against the INTERNAL POLICY CONTEXT and return a JSON compliance verdict. "
            "Use only evidence present in the context. If evidence is insufficient, return INSUFFICIENT_EVIDENCE. "
            "Output raw JSON only — no markdown fences, no prose, no thinking tags.\n\n"
            "INTERNAL POLICY CONTEXT:\n"
            "---------------------\n"
            "{context_str}\n"
            "---------------------\n\n"
            "REGULATION:\n"
            "{query_str}\n\n"
            "JSON schema (required keys):\n"
            "{\n"
            '  "status": "NON_COMPLIANT" | "COMPLIANT" | "INSUFFICIENT_EVIDENCE",\n'
            '  "reason": "<concise executive summary (max 2 sentences)>",\n'
            '  "findings": [{\n'
            '    "source_document": "<filename>",\n'
            '    "exact_quotation": "<verbatim policy text or None>",\n'
            '    "regulatory_provision": "<provision evaluated>",\n'
            '    "discrepancy": "<concise explanation>",\n'
            '    "recommended_action": "<remediation or None>",\n'
            '    "confidence_assessment": "<uncertainty note>"\n'
            '  }],\n'
            '  "recommended_action": "<overall remediation>",\n'
            '  "limitations": "Automated screening; requires legal counsel review."\n'
            "}\n"
        )
        qa_prompt_tmpl = PromptTemplate(qa_prompt_tmpl_str)

        try:
            query_engine = get_compliance_query_engine(
                embed_model_name=selected_embed,
                collection_name=COLLECTION_NAME,
                llm_model_name=selected_llm,
                base_url=ollama_url,
            )
            query_engine.update_prompts({"response_synthesizer:text_qa_template": qa_prompt_tmpl})

            for idx, c in enumerate(eval_clauses):
                pct = (idx + 1) / len(eval_clauses)
                progress_bar.progress(pct, text=f"Evaluating ({idx+1}/{len(eval_clauses)}): {c['clause_title']}...")
                _t_c_start = time.perf_counter()

                raw_resp = query_engine.query(c["text"])
                nodes = getattr(raw_resp, 'source_nodes', [])
                structured_res = clean_and_parse_json(raw_resp.response)
                verified = verify_finding_evidence(structured_res.get("findings", []), nodes)
                _t_c = time.perf_counter() - _t_c_start

                status = structured_res.get("status", "INSUFFICIENT_EVIDENCE")

                saved_id = audit_db.save_audit_record(
                    regulation_text=c["text"],
                    status=status,
                    reason=structured_res.get("reason", ""),
                    findings=verified,
                    recommended_action=structured_res.get("recommended_action", ""),
                    regulation_title=f"{suite_choice}: {c['clause_title']}",
                    model_used=selected_llm,
                    embedding_model=selected_embed,
                    vector_dim=active_embed_dim,
                    chunks_retrieved=len(nodes),
                    execution_time_seconds=_t_c
                )

                batch_results.append({
                    "id": saved_id,
                    "title": c["clause_title"],
                    "text": c["text"],
                    "status": status,
                    "reason": structured_res.get("reason", ""),
                    "findings": verified,
                    "recommended_action": structured_res.get("recommended_action", ""),
                    "latency": round(_t_c, 2)
                })

            progress_bar.progress(1.0, text="✓ Batch evaluation completed!")
            _total_batch_time = round(time.perf_counter() - _batch_start, 2)

            compliant_c = sum(1 for r in batch_results if r["status"] == "COMPLIANT")
            non_compliant_c = sum(1 for r in batch_results if r["status"] == "NON_COMPLIANT")
            total_c = len(batch_results)
            batch_score = round((compliant_c / total_c) * 100, 1) if total_c > 0 else 0.0

            st.write("")
            with st.container(border=True):
                st.markdown(f"### 📋 Batch Audit Summary Report &bull; `{suite_choice}`")
                st.markdown(f"**Total Clauses:** {total_c} &nbsp;|&nbsp; ✅ Compliant: **{compliant_c}** &nbsp;|&nbsp; 🚨 Violations: **{non_compliant_c}** &nbsp;|&nbsp; ⏱️ Latency: **{_total_batch_time}s**")
                
                score_color = "#10b981" if batch_score >= 80 else ("#f59e0b" if batch_score >= 50 else "#ef4444")
                st.markdown(f"<h2 style='color:{score_color}; margin: 8px 0;'>Batch Compliance Score: {batch_score}%</h2>", unsafe_allow_html=True)

                batch_records_for_pdf = audit_db.get_audit_records(limit=total_c)
                batch_pdf = audit_db.export_audits_pdf(records=batch_records_for_pdf)
                st.download_button(
                    label="📥 Download Batch Audit Report (PDF)",
                    data=batch_pdf,
                    file_name=f"batch_audit_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                    mime="application/pdf",
                    key="dl_batch_pdf"
                )

            st.markdown("#### Clause-by-Clause Audit Findings")
            for r in batch_results:
                badge_color = "#10b981" if r["status"] == "COMPLIANT" else ("#ef4444" if r["status"] == "NON_COMPLIANT" else "#f59e0b")
                with st.expander(f"{r['title']} — {r['status']} ({r['latency']}s)", expanded=(r["status"] == "NON_COMPLIANT")):
                    st.markdown(f"**Status:** <span style='color:{badge_color}; font-weight:700;'>{r['status']}</span> (Audit #{r['id']})", unsafe_allow_html=True)
                    st.markdown(f"**Executive Summary:** {html.escape(r['reason'])}")
                    if r.get("recommended_action"):
                        st.markdown(f"**Remediation:** `{html.escape(r['recommended_action'])}`")
                    if r.get("findings"):
                        for f in r["findings"]:
                            st.caption(f"Flagged: {f.get('source_document')} - {f.get('discrepancy')}")

        except Exception as err:
            st.error(f"Batch execution error: {err}")


def render_audit_history_tab():
    st.markdown("<h2 class='theme-heading-h2'>📜 Audit History Tracker</h2>", unsafe_allow_html=True)
    st.markdown("<p class='theme-subtext'>Chronological record of all statutory and internal compliance audits performed.</p>", unsafe_allow_html=True)

    stats = audit_db.calculate_health_score()
    
    # Top KPI Metrics Bar
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    with m_col1:
        st.metric("Total Audits Run", stats["total_audits"])
    with m_col2:
        st.metric("Passed (Compliant)", stats["compliant_count"])
    with m_col3:
        st.metric("Violations Flagged", stats["non_compliant_count"])
    with m_col4:
        st.metric("Inconclusive", stats["insufficient_count"])

    st.markdown("<hr class='theme-divider'>", unsafe_allow_html=True)

    # Filter & Export Bar
    f_col1, f_col2, f_col3, f_col4, f_col5 = st.columns([1.6, 2.2, 1.0, 1.0, 1.0])
    with f_col1:
        status_choice = st.selectbox(
            "Filter Verdict",
            options=["ALL", "NON_COMPLIANT", "COMPLIANT", "INSUFFICIENT_EVIDENCE"],
            key="hist_filter_status"
        )
    with f_col2:
        search_query = st.text_input(
            "Search Audits",
            placeholder="Search regulations, findings...",
            key="hist_search_query"
        )

    records = audit_db.get_audit_records(
        status_filter=status_choice,
        search_query=search_query,
        limit=100
    )

    with f_col3:
        csv_data = audit_db.export_audits_csv()
        st.download_button(
            label="📥 CSV",
            data=csv_data,
            file_name=f"compliance_audit_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )
    with f_col4:
        json_data = audit_db.export_audits_json()
        st.download_button(
            label="📥 JSON",
            data=json_data,
            file_name=f"compliance_audit_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True
        )
    with f_col5:
        pdf_data = audit_db.export_audits_pdf(records=records)
        st.download_button(
            label="📥 PDF",
            data=pdf_data,
            file_name=f"compliance_audit_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
            use_container_width=True
        )

    if not records:
        st.info("No audit records found matching the current search/filter criteria.")
        return

    st.write(f"Showing **{len(records)}** audit record(s):")

    for rec in records:
        status = rec.get("status", "INSUFFICIENT_EVIDENCE")
        badge_class = "badge-compliant" if status == "COMPLIANT" else ("badge-non-compliant" if status == "NON_COMPLIANT" else "badge-insufficient")
        badge_symbol = "✅ COMPLIANT" if status == "COMPLIANT" else ("🚨 NON-COMPLIANT" if status == "NON_COMPLIANT" else "⚠️ INSUFFICIENT EVIDENCE")

        with st.container(border=True):
            hdr_left, hdr_right = st.columns([3, 1])
            with hdr_left:
                st.markdown(
                    f"**Audit #{rec['id']}** &nbsp;|&nbsp; 🕒 `{rec['timestamp']}` &nbsp;|&nbsp; "
                    f"<span class='{badge_class}'>{badge_symbol}</span>",
                    unsafe_allow_html=True
                )
                title = rec.get("regulation_title") or "Regulatory Check"
                st.markdown(f"#### {html.escape(title)}")
            with hdr_right:
                st.caption(f"🤖 `{rec.get('model_used', 'N/A')}`")
                st.caption(f"⚡ `{rec.get('execution_time_seconds', 0.0)}s`")

            st.markdown(f"**Executive Summary:** {html.escape(rec.get('reason', 'N/A'))}")

            if rec.get("recommended_action"):
                st.markdown(f"**Action Required:** `{rec.get('recommended_action')}`")

            with st.expander("🔍 View Full Audit Details & Evidence Chunks", expanded=False):
                st.markdown("**Evaluated Regulatory Text:**")
                st.text(rec.get("regulation_text", ""))

                findings = rec.get("findings", [])
                if findings:
                    st.markdown("**Detailed Discrepancies & Quotations:**")
                    for idx, f in enumerate(findings):
                        prov = f.get("regulatory_provision", "Provision")
                        src = f.get("source_document", "Context")
                        quote = f.get("exact_quotation", "None")
                        disc = f.get("discrepancy", "N/A")
                        st.markdown(f"- **Finding #{idx+1} ({prov})** `[{src}]`")
                        if quote and quote != "None":
                            st.caption(f"Policy Quote: \"{quote}\"")
                        st.write(f"Explanation: {disc}")

                sources = rec.get("policy_sources", [])
                if sources:
                    st.markdown(f"**Policy Documents Referenced:** {', '.join([f'`{s}`' for s in sources])}")

            # Action buttons for single audit
            btn_col_pdf, btn_col_del = st.columns([2.5, 1])
            with btn_col_pdf:
                try:
                    single_pdf = audit_db.export_single_audit_pdf(rec['id'])
                    st.download_button(
                        label="📄 Download PDF Certificate",
                        data=single_pdf,
                        file_name=f"compliance_certificate_audit_{rec['id']}.pdf",
                        mime="application/pdf",
                        key=f"dl_pdf_single_{rec['id']}",
                        use_container_width=True
                    )
                except Exception:
                    pass
            with btn_col_del:
                if st.button("🗑️ Delete", key=f"del_rec_{rec['id']}", help="Remove this audit record from history", use_container_width=True):
                    audit_db.delete_audit_record(rec['id'])
                    st.toast(f"Deleted audit record #{rec['id']}", icon="🗑️")
                    st.rerun()

    st.markdown("<hr class='theme-divider'>", unsafe_allow_html=True)
    with st.expander("⚠️ Database Maintenance (Purge History)", expanded=False):
        st.warning("This will permanently delete all saved audit entries from `audit_history.db`.")
        confirm_purge = st.checkbox("I understand and confirm that I want to wipe all audit records.", key="confirm_purge_audits")
        if st.button("Clear All History", type="secondary", disabled=not confirm_purge):
            count = audit_db.clear_all_audits()
            st.success(f"Cleared {count} audit records.")
            st.rerun()


def render_health_score_tab():
    st.markdown("<h2 class='theme-heading-h2'>📊 Compliance Health Score & Analytics</h2>", unsafe_allow_html=True)
    st.markdown("<p class='theme-subtext'>Real-time organizational compliance posture, risk concentration, and remediation priorities.</p>", unsafe_allow_html=True)

    stats = audit_db.calculate_health_score()

    score_pct = stats["health_score_pct"]
    rating_color = stats["rating_color"]
    rating_label = stats["rating_label"]

    with st.container(border=True):
        sc_col1, sc_col2 = st.columns([1.5, 2.5])
        with sc_col1:
            st.markdown(
                f"""
                <div style='text-align: center; padding: 20px;'>
                    <div style='font-size: 58px; font-weight: 800; color: {rating_color}; line-height: 1;'>
                        {score_pct}%
                    </div>
                    <div style='font-size: 13px; font-weight: 700; color: {rating_color}; letter-spacing: 0.08em; margin-top: 8px;'>
                        {rating_label}
                    </div>
                    <p style='color: var(--text-muted); font-size: 12px; margin-top: 10px;'>
                        Compliance Health Index based on {stats['total_audits']} evaluated benchmarks
                    </p>
                </div>
                """,
                unsafe_allow_html=True
            )
        with sc_col2:
            st.markdown("#### Posture Evaluation Summary")
            if score_pct >= 90:
                st.success("🟢 **Strong Compliance Posture**: Internal policies align closely with enacted regulatory mandates. Minimal legal remediation needed.")
            elif score_pct >= 75:
                st.info("🔵 **Acceptable Alignment**: Majority of policies conform to standards, but targeted updates are required in specific policy clauses.")
            elif score_pct >= 50:
                st.warning("🟡 **Elevated Drift Warning**: Noticeable policy drift detected. Multiple company guidelines violate current statutory provisions.")
            else:
                st.error("🔴 **Critical Legal Exposure**: Severe compliance vulnerabilities detected across core operational policies. Immediate revision mandated.")

            st.write(f"- Evaluated Statutory Audits: **{stats['total_audits']}**")
            st.write(f"- Compliant Policies: **{stats['compliant_count']}** | Non-Compliant Gaps: **{stats['non_compliant_count']}**")
            st.write(f"- Inconclusive / Insufficient Evidence: **{stats['insufficient_count']}**")

    st.markdown("<hr class='theme-divider'>", unsafe_allow_html=True)

    # 2-Column Analytics: High-Risk Policies & Trend Stream
    r_col1, r_col2 = st.columns([1, 1], gap="large")

    with r_col1:
        st.markdown("<h3 class='theme-heading-h3'>🚨 High-Risk Policy Vulnerabilities</h3>", unsafe_allow_html=True)
        st.markdown("<p class='theme-subtext'>Internal policy documents cited most frequently in non-compliance flags:</p>", unsafe_allow_html=True)

        high_risk = stats.get("high_risk_policies", [])
        if not high_risk:
            st.success("✓ No policy documents currently flagged with active compliance conflicts.")
        else:
            for item in high_risk:
                p_name = item["policy"]
                conflicts = item["conflicts"]
                with st.container(border=True):
                    st.markdown(f"**📄 `{p_name}`**")
                    st.markdown(f"<span style='color:#ef4444; font-weight:700;'>{conflicts} Non-Compliance Conflict(s)</span>", unsafe_allow_html=True)
                    st.caption("Action: Review and amend document clauses to match statutory requirements.")

    with r_col2:
        st.markdown("<h3 class='theme-heading-h3'>📈 Compliance Trend Stream</h3>", unsafe_allow_html=True)
        st.markdown("<p class='theme-subtext'>Trajectory of recent compliance audits:</p>", unsafe_allow_html=True)

        trend = stats.get("recent_trend", [])
        if not trend:
            st.info("Run an audit to establish compliance trajectory.")
        else:
            trend_badges = []
            for idx, status in enumerate(trend):
                if status == "COMPLIANT":
                    trend_badges.append(f"<span style='background:rgba(16,185,129,0.2); color:#10b981; padding:4px 8px; border-radius:6px; font-size:11px; font-weight:700; margin:2px;'>PASS</span>")
                elif status == "NON_COMPLIANT":
                    trend_badges.append(f"<span style='background:rgba(239,68,68,0.2); color:#ef4444; padding:4px 8px; border-radius:6px; font-size:11px; font-weight:700; margin:2px;'>FAIL</span>")
                else:
                    trend_badges.append(f"<span style='background:rgba(245,158,11,0.2); color:#f59e0b; padding:4px 8px; border-radius:6px; font-size:11px; font-weight:700; margin:2px;'>INSUFF</span>")

            st.markdown(f"<div style='display:flex; flex-wrap:wrap; gap:6px; margin-bottom:15px;'>{' '.join(trend_badges)}</div>", unsafe_allow_html=True)

            pass_rate = round((stats["compliant_count"] / max(stats["total_audits"], 1)) * 100, 1)
            st.progress(pass_rate / 100.0, text=f"Cumulative Pass Rate: {pass_rate}%")


def render_drift_monitor_tab(selected_embed: str, selected_llm: str, ollama_url: str, active_embed_dim: int | None):
    st.markdown("<h2 class='theme-heading-h2'>🚨 Continuous Policy Drift Monitor</h2>", unsafe_allow_html=True)
    st.markdown("<p class='theme-subtext'>Proactively evaluate how emerging statutes and regulatory revisions create policy drift against your internal rules.</p>", unsafe_allow_html=True)

    preset_name = st.selectbox(
        "Select Emerging Regulatory Revision Benchmark",
        options=list(DRIFT_PRESETS.keys()) + ["Custom Statutory Update..."],
        key="drift_preset_choice"
    )

    if preset_name in DRIFT_PRESETS:
        info = DRIFT_PRESETS[preset_name]
        d_title = info["title"]
        d_cat = info["category"]
        d_sev = info["severity"]
        d_desc = info["description"]
        d_text = info["text"]

        sev_color = "#ef4444" if d_sev == "CRITICAL" else ("#f59e0b" if d_sev == "HIGH" else "#3b82f6")
        st.markdown(
            f"""
            <div class='compliance-card' style='padding: 16px; margin-bottom: 15px;'>
                <div style='display: flex; justify-content: space-between; align-items: center;'>
                    <strong style='font-size: 15px;'>{html.escape(d_title)}</strong>
                    <span style='background: {sev_color}22; border: 1px solid {sev_color}; color: {sev_color}; padding: 3px 10px; border-radius: 12px; font-size: 11px; font-weight: 700;'>
                        POTENTIAL {d_sev} IMPACT
                    </span>
                </div>
                <p style='color: var(--text-muted); font-size: 13px; margin: 6px 0 0 0;'>
                    <strong>Domain:</strong> {html.escape(d_cat)} | {html.escape(d_desc)}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        d_title = "Custom Regulatory Update"
        d_text = st.text_area("Enter Custom Statutory Text:", height=150, key="custom_drift_text")

    st.markdown("**Mandate Text Under Inspection:**")
    eval_text = st.text_area("Regulatory Mandate", value=d_text, height=180, key="drift_eval_box", label_visibility="collapsed")

    if st.button("⚡ Run Instant Policy Drift Evaluation", type="primary", key="btn_run_drift"):
        if not eval_text.strip():
            st.error("Please enter or select a regulatory mandate to evaluate.")
            return

        with st.spinner("Analyzing semantic drift across all indexed policy documents..."):
            try:
                _t_start = time.perf_counter()
                engine = get_compliance_query_engine(
                    embed_model_name=selected_embed,
                    collection_name=COLLECTION_NAME,
                    llm_model_name=selected_llm,
                    base_url=ollama_url,
                )
                qa_prompt_tmpl_str = (
                    "Compare the REGULATION below against the INTERNAL POLICY CONTEXT and return a JSON compliance verdict. "
                    "Use only evidence present in the context. If evidence is insufficient, return INSUFFICIENT_EVIDENCE. "
                    "Output raw JSON only — no markdown fences, no prose, no thinking tags.\n\n"
                    "INTERNAL POLICY CONTEXT:\n"
                    "---------------------\n"
                    "{context_str}\n"
                    "---------------------\n\n"
                    "REGULATION:\n"
                    "{query_str}\n\n"
                    "JSON schema (required keys):\n"
                    "{\n"
                    '  "status": "NON_COMPLIANT" | "COMPLIANT" | "INSUFFICIENT_EVIDENCE",\n'
                    '  "reason": "<concise executive summary (max 2 sentences)>",\n'
                    '  "findings": [{\n'
                    '    "source_document": "<filename>",\n'
                    '    "exact_quotation": "<verbatim policy text or None>",\n'
                    '    "regulatory_provision": "<provision evaluated>",\n'
                    '    "discrepancy": "<concise explanation>",\n'
                    '    "recommended_action": "<remediation or None>",\n'
                    '    "confidence_assessment": "<uncertainty note>"\n'
                    '  }],\n'
                    '  "recommended_action": "<overall remediation>",\n'
                    '  "limitations": "Automated screening; requires legal counsel review."\n'
                    "}\n"
                )
                engine.update_prompts({"response_synthesizer:text_qa_template": PromptTemplate(qa_prompt_tmpl_str)})
                raw_resp = engine.query(eval_text)
                _t_total = time.perf_counter() - _t_start

                nodes = getattr(raw_resp, 'source_nodes', [])
                structured_res = clean_and_parse_json(raw_resp.response)
                findings = verify_finding_evidence(structured_res.get("findings", []), nodes)

                status = structured_res.get("status", "INSUFFICIENT_EVIDENCE")
                if status == "NON_COMPLIANT":
                    st.error("🚨 **POLICY DRIFT DETECTED**: Active conflicts identified between internal policies and this new regulation.")
                elif status == "COMPLIANT":
                    st.success("🟢 **ZERO POLICY DRIFT**: Internal policies already conform to this regulatory mandate.")
                else:
                    st.warning("⚠️ **INSUFFICIENT POLICY EVIDENCE**: Internal policies do not sufficiently address this domain.")

                render_compliance_report(
                    structured_res=structured_res,
                    verified_findings=findings,
                    selected_llm=selected_llm,
                    selected_embed=selected_embed,
                    active_embed_dim=active_embed_dim
                )

                # Persist to audit DB
                audit_id = audit_db.save_audit_record(
                    regulation_text=eval_text,
                    status=status,
                    reason=structured_res.get("reason", ""),
                    findings=findings,
                    recommended_action=structured_res.get("recommended_action", ""),
                    regulation_title=d_title,
                    model_used=selected_llm,
                    embedding_model=selected_embed,
                    vector_dim=active_embed_dim,
                    chunks_retrieved=len(nodes),
                    execution_time_seconds=_t_total
                )
                st.toast(f"Drift evaluation logged in Audit History (#{audit_id})", icon="💾")

            except Exception as err:
                st.error(f"Drift analysis failed: {err}")


def main():
    initialize_directories()
    sync_theme_bridge()
    render_custom_css()

    # Sidebar Construction
    with st.sidebar:
        st.markdown("<h2 class='theme-heading-h2'>⚙️ Compliance System</h2>", unsafe_allow_html=True)
        st.markdown("<p class='theme-subtext'>Fully Local AI Pipeline (Ollama + Local Embeddings + Qdrant).</p>", unsafe_allow_html=True)
        
        st.markdown("<hr class='theme-divider'>", unsafe_allow_html=True)
        st.markdown("<h3 class='theme-heading-h3'>🤖 Model Configurations</h3>", unsafe_allow_html=True)
        
        ollama_url = st.text_input("Ollama Base URL", value=OLLAMA_BASE_URL, key="ollama_base_url")

        # Probe Ollama for installed models to provide intelligent selection
        ollama_reachable, _, available_models = check_ollama_status(ollama_url, "")

        # Format model selection options
        model_options = []
        model_label_map = {}
        for m in available_models:
            if "1.7b" in m.lower():
                label = f"{m} (⚡ Ultra-Fast ~3s • 100% VRAM)"
            elif "8b" in m.lower():
                label = f"{m} (🧠 Deep Audit ~8s • Heavy)"
            else:
                label = f"{m}"
            model_options.append(m)
            model_label_map[m] = label

        if not model_options:
            model_options = [DEFAULT_LLM_MODEL, "qwen3:8b", "qwen3:1.7b"]
            for m in model_options:
                model_label_map[m] = m

        # Choose default index (prioritizing 1.7b if available)
        pref_default = "qwen3:1.7b" if any("1.7b" in m for m in model_options) else DEFAULT_LLM_MODEL
        def_idx = 0
        for i, opt in enumerate(model_options):
            if opt.lower() == pref_default.lower() or opt.lower().startswith(pref_default.lower()):
                def_idx = i
                break

        selected_llm = st.selectbox(
            "Primary LLM Model",
            options=model_options,
            index=def_idx,
            format_func=lambda x: model_label_map.get(x, x),
            key="llm_model_local"
        )
        selected_embed = st.text_input("Embedding Model ID", value=DEFAULT_EMBEDDING_MODEL, key="embed_model_local")

        # Local System Status Checks (Real validations)
        st.markdown("<hr class='theme-divider'>", unsafe_allow_html=True)
        st.markdown("<h3 class='theme-heading-h3'>💻 Local AI Status</h3>", unsafe_allow_html=True)

        model_available = any(
            selected_llm.lower() == m.lower() or 
            selected_llm.lower() == m.split(":")[0].lower() or
            m.lower().startswith(selected_llm.lower())
            for m in available_models
        ) if ollama_reachable else False
        embed_model_instance, active_embed_dim, embed_err = validate_and_load_embedding_model(selected_embed)
        indexed_points, vector_dim = check_qdrant_status()
        is_index_compatible, compat_msg, index_meta = check_index_compatibility(selected_embed, active_embed_dim)

        if ollama_reachable:
            st.markdown(f"<div class='status-item-ok'>✓ Ollama connected ({html.escape(ollama_url)})</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='status-item-err'>❌ Ollama unreachable at {html.escape(ollama_url)}</div>", unsafe_allow_html=True)

        if model_available:
            st.markdown(f"<div class='status-item-ok'>✓ Local model available ({html.escape(selected_llm)})</div>", unsafe_allow_html=True)
        elif ollama_reachable:
            st.markdown(f"<div class='status-item-warn'>⚠️ Model '{html.escape(selected_llm)}' not found in Ollama.</div>", unsafe_allow_html=True)

        if embed_err is None and embed_model_instance is not None:
            st.markdown(f"<div class='status-item-ok'>✓ Local embeddings active ({active_embed_dim}-dim)</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='status-item-err'>❌ Embedding model failed: {html.escape(str(embed_err))}</div>", unsafe_allow_html=True)
        
        if indexed_points > 0:
            st.markdown(f"<div class='status-item-ok'>✓ Qdrant connected ({indexed_points} points)</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='status-item-warn'>⚠️ Qdrant index empty</div>", unsafe_allow_html=True)

        if is_index_compatible:
            st.markdown(f"<div class='status-item-ok'>✓ Index compatible ({html.escape(selected_embed)})</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='status-item-warn'>⚠️ {html.escape(compat_msg)}</div>", unsafe_allow_html=True)

        # Document Staging & Upload
        st.markdown("<hr class='theme-divider'>", unsafe_allow_html=True)
        st.markdown("<h3 class='theme-heading-h3'>📁 Policy Ingestion</h3>", unsafe_allow_html=True)
        st.caption("Upload policy documents (.pdf, .txt, .md up to 2 GB)")
        
        uploaded_files = st.file_uploader(
            "Load regulatory guidelines", 
            type=["pdf", "txt", "md"], 
            accept_multiple_files=True,
            label_visibility="collapsed"
        )
        
        if uploaded_files:
            saved_count = 0
            for uploaded_file in uploaded_files:
                clean_name = sanitize_filename(uploaded_file.name)
                f_size = getattr(uploaded_file, "size", 0)
                if f_size == 0:
                    st.warning(f"Skipped empty file: {clean_name}")
                    continue

                target_path = os.path.abspath(os.path.join(POLICIES_DIR, clean_name))
                policies_abs = os.path.abspath(POLICIES_DIR)
                if not target_path.startswith(policies_abs):
                    st.error(f"Invalid path traversal attempt: {clean_name}")
                    continue

                # Stream large files in 8MB chunks to prevent memory bloat on 1-2 GB documents
                uploaded_file.seek(0)
                with open(target_path, "wb") as f:
                    while chunk := uploaded_file.read(8 * 1024 * 1024):
                        f.write(chunk)
                saved_count += 1
                
            if saved_count > 0:
                st.toast(f"Staged {saved_count} new file(s). Click Rebuild Vector Index to index.", icon="📥")
            
        st.markdown("<p style='color:var(--text-muted); font-size:12px; margin-top:10px;'>Policy Documents Manager:</p>", unsafe_allow_html=True)
        indexed_docs = set(index_meta.get("documents", [])) if index_meta else set()

        policy_files = [f for f in sorted(os.listdir(POLICIES_DIR)) if os.path.isfile(os.path.join(POLICIES_DIR, f))]
        for filename in policy_files:
            fp = os.path.join(POLICIES_DIR, filename)
            f_size_str = format_file_size(os.path.getsize(fp))
            is_indexed = filename in indexed_docs
            badge = "✓ INDEXED" if is_indexed else "⏳ STAGED"
            badge_color = "#10b981" if is_indexed else "#f59e0b"

            with st.expander(f"📄 {filename} ({f_size_str})", expanded=False):
                st.caption(f"Status: <span style='color:{badge_color}; font-weight:700;'>{badge}</span> &bull; {f_size_str}", unsafe_allow_html=True)
                try:
                    with open(fp, "r", encoding="utf-8", errors="ignore") as pf:
                        content_preview = pf.read(1500)
                    st.text_area("Preview", value=content_preview, height=100, disabled=True, key=f"prev_{filename}")
                except Exception as read_err:
                    st.caption(f"Could not preview: {read_err}")

                col_d_chk, col_d_btn = st.columns([1.2, 1])
                with col_d_chk:
                    confirm_del = st.checkbox("Confirm", key=f"chk_del_{filename}")
                with col_d_btn:
                    if st.button("🗑️ Delete", key=f"btn_del_{filename}", disabled=not confirm_del, use_container_width=True):
                        try:
                            os.remove(fp)
                            st.toast(f"Deleted {filename}. Click Rebuild to update index.", icon="🗑️")
                            get_compliance_query_engine.clear()
                            check_qdrant_status.clear()
                            st.rerun()
                        except Exception as del_err:
                            st.error(f"Failed to delete: {del_err}")
            
        st.write("")
        if st.button("🔄 Rebuild Vector Index"):
            if not ollama_reachable:
                st.error("Ollama local service is unavailable. Please start Ollama and try again.")
            elif embed_err is not None:
                st.error(f"Cannot build index: Embedding model validation failed ({embed_err}).")
            else:
                with st.spinner("Compiling embeddings with local model and safely building Qdrant index..."):
                    try:
                        num_docs, indexed_names = run_ingestion(selected_embed, selected_llm, ollama_url)
                        st.success(f"Local index built successfully! Indexed {num_docs} chunks across {len(indexed_names)} documents.")
                        # Invalidate cached query engine and qdrant status so the next
                        # analysis uses the freshly built index, not a stale cached one.
                        get_compliance_query_engine.clear()
                        check_qdrant_status.clear()
                        st.rerun()
                    except Exception as e:
                        st.error(f"Ingestion failed: {e}")

        # Vector storage health indicator
        st.markdown(
            f"""
            <div class='metric-container'>
                <div class='metric-val'>{indexed_points}</div>
                <div class='metric-lbl'>Stored Vector Embeddings ({vector_dim or 0}-dim)</div>
            </div>
            """, 
            unsafe_allow_html=True
        )

    # Main Body Panel Construction
    st.markdown('<h1 class="saas-title">🛡️ AI Compliance & Policy Drift Monitor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="saas-subtitle">Enterprise-grade local compliance checking powered by Ollama & Qdrant.</p>', unsafe_allow_html=True)

    tab_audit, tab_history, tab_health, tab_drift = st.tabs([
        "🔍 Real-Time Compliance Audit",
        "📜 Audit History Tracker",
        "📊 Compliance Health Score",
        "🚨 Policy Drift Monitor"
    ])

    with tab_audit:
        audit_mode = st.radio(
            "Evaluation Mode",
            options=["📝 Single Regulation Analysis", "📚 Batch Regulatory Clause Audit"],
            horizontal=True,
            key="audit_eval_mode_toggle"
        )
        st.write("")

        if audit_mode == "📚 Batch Regulatory Clause Audit":
            batch_can_run = indexed_points > 0 and is_index_compatible and ollama_reachable and model_available and embed_err is None
            if not batch_can_run:
                if indexed_points == 0:
                    st.warning("⚠️ Vector database is empty. Please rebuild index in the sidebar first.")
                elif not ollama_reachable:
                    st.error(f"🚨 Ollama is unreachable at {ollama_url}.")
                elif not model_available:
                    st.warning(f"⚠️ Model '{selected_llm}' is not available in Ollama.")
            render_batch_audit_view(
                selected_embed=selected_embed,
                selected_llm=selected_llm,
                ollama_url=ollama_url,
                active_embed_dim=active_embed_dim,
                indexed_points=indexed_points,
                can_run=batch_can_run
            )
        else:
            col_left, col_right = st.columns([1, 1], gap="large")

            with col_left:
                st.markdown("<h3 class='theme-heading-h3'>⚖️ Regulatory Input</h3>", unsafe_allow_html=True)
                st.markdown("<p class='theme-subtext'>Evaluate laws against your policy vector database via text or file:</p>", unsafe_allow_html=True)

                reg_input_method = st.radio(
                    "Regulatory Input Method",
                    options=["✍️ Direct Text Entry", "📄 Upload Document (PDF / TXT / MD)"],
                    horizontal=True,
                    key="reg_input_method_radio"
                )

                if reg_input_method == "📄 Upload Document (PDF / TXT / MD)":
                    uploaded_reg_files = st.file_uploader(
                        "Upload Regulation PDF or Text Document",
                        type=["pdf", "txt", "md"],
                        accept_multiple_files=True,
                        key="reg_file_uploader",
                        help="Upload 1, 2 or more PDF/TXT files to evaluate against your policy database"
                    )

                    if not uploaded_reg_files:
                        st.info("👆 Please upload one or more regulatory PDF or TXT files above to extract statutory text.")
                        regulation_input = ""
                    else:
                        file_names = [f.name for f in uploaded_reg_files]
                        if len(uploaded_reg_files) == 1:
                            target_file = uploaded_reg_files[0]
                            extracted_content = extract_text_from_file(target_file)
                            st.caption(f"✓ Extracted text from `{target_file.name}` ({format_file_size(target_file.size)})")
                            regulation_input = st.text_area(
                                "Extracted Regulatory Content (Editable)",
                                value=extracted_content,
                                height=260,
                                key="reg_uploaded_text_single"
                            )
                        else:
                            # 2 or more files uploaded!
                            st.success(f"✓ Uploaded {len(uploaded_reg_files)} regulatory documents.")
                            doc_select_mode = st.radio(
                                "Select Document to Audit:",
                                options=["Merge & Audit All Uploaded Documents"] + [f"Audit: {name}" for name in file_names],
                                horizontal=False,
                                key="multi_doc_select_radio"
                            )

                            if doc_select_mode == "Merge & Audit All Uploaded Documents":
                                combined_texts = []
                                for uf in uploaded_reg_files:
                                    txt = extract_text_from_file(uf)
                                    combined_texts.append(f"=== REGULATION DOCUMENT: {uf.name} ===\n{txt}")
                                merged_text = "\n\n".join(combined_texts)
                                st.caption(f"Combined {len(uploaded_reg_files)} documents into a unified regulatory audit.")
                                regulation_input = st.text_area(
                                    "Combined Regulatory Content (Editable)",
                                    value=merged_text,
                                    height=230,
                                    key="reg_uploaded_text_combined"
                                )
                            else:
                                target_name = doc_select_mode.replace("Audit: ", "")
                                target_file = next(f for f in uploaded_reg_files if f.name == target_name)
                                extracted_content = extract_text_from_file(target_file)
                                st.caption(f"Auditing `{target_name}` ({format_file_size(target_file.size)})")
                                regulation_input = st.text_area(
                                    f"Extracted Content: {target_name}",
                                    value=extracted_content,
                                    height=230,
                                    key=f"reg_uploaded_text_{target_name}"
                                )
                else:
                    regulation_input = st.text_area(
                        "Regulatory Text Input Box", 
                        value=DEFAULT_MOCK_REGULATION, 
                        height=360,
                        label_visibility="collapsed"
                    )

            with col_right:
                st.markdown("<h3 class='theme-heading-h3'>🔍 Audit Orchestration</h3>", unsafe_allow_html=True)
                st.markdown("<p class='theme-subtext'>Verify compatibility between your internal policies and regulations:</p>", unsafe_allow_html=True)
                st.write("")
                st.write("")
            
                # Check system readiness
                can_run = True
                if indexed_points == 0:
                    st.markdown(
                        """
                        <div class='compliance-card' style='border-color: rgba(245, 158, 11, 0.4);'>
                            <strong style='color:#f59e0b;'>⚠️ Database Empty</strong>
                            <p style='color:var(--text-secondary); font-size:14px; margin-top:5px;'>Please click 'Rebuild Vector Index' in the left sidebar to generate local vector embeddings for your policy files.</p>
                        </div>
                        """, 
                        unsafe_allow_html=True
                    )
                    can_run = False
                elif not is_index_compatible:
                    st.markdown(
                        f"""
                        <div class='compliance-card' style='border-color: rgba(245, 158, 11, 0.4);'>
                            <strong style='color:#f59e0b;'>⚠️ Index Incompatible</strong>
                            <p style='color:var(--text-secondary); font-size:14px; margin-top:5px;'>{html.escape(compat_msg)}</p>
                        </div>
                        """, 
                        unsafe_allow_html=True
                    )
                    can_run = False
                elif not ollama_reachable:
                    st.markdown(
                        f"""
                        <div class='compliance-card' style='border-color: rgba(239, 68, 68, 0.4);'>
                            <strong style='color:#ef4444;'>🚨 Ollama Offline</strong>
                            <p style='color:var(--text-secondary); font-size:14px; margin-top:5px;'>Local AI service is unavailable. Please start Ollama at <code>{html.escape(ollama_url)}</code>.</p>
                        </div>
                        """, 
                        unsafe_allow_html=True
                    )
                    can_run = False
                elif not model_available:
                    st.markdown(
                        f"""
                        <div class='compliance-card' style='border-color: rgba(245, 158, 11, 0.4);'>
                            <strong style='color:#f59e0b;'>⚠️ Model Not Installed</strong>
                            <p style='color:var(--text-secondary); font-size:14px; margin-top:5px;'>The configured Ollama model <code>{html.escape(selected_llm)}</code> is not pulled in Ollama.</p>
                        </div>
                        """, 
                        unsafe_allow_html=True
                    )
                    can_run = False
                elif embed_err is not None:
                    st.markdown(
                        f"""
                        <div class='compliance-card' style='border-color: rgba(239, 68, 68, 0.4);'>
                            <strong style='color:#ef4444;'>🚨 Embedding Model Error</strong>
                            <p style='color:var(--text-secondary); font-size:14px; margin-top:5px;'>{html.escape(str(embed_err))}</p>
                        </div>
                        """, 
                        unsafe_allow_html=True
                    )
                    can_run = False

                run_analysis = st.button("Run Compliance Analysis", type="primary" if can_run else "secondary", disabled=not can_run)

                st.markdown("<hr class='theme-divider' style='margin: 25px 0 !important;'>", unsafe_allow_html=True)

                # Execution Sequence
                if run_analysis:
                    if not regulation_input.strip():
                        st.error("No regulatory constraints entered.")
                    else:
                        raw_response = None
                        retrieved_nodes = []
                        _t_analysis_start = time.perf_counter()

                        qa_prompt_tmpl_str = (
                            "Compare the REGULATION below against the INTERNAL POLICY CONTEXT and return a JSON compliance verdict. "
                            "Use only evidence present in the context. If evidence is insufficient, return INSUFFICIENT_EVIDENCE. "
                            "Output raw JSON only — no markdown fences, no prose, no thinking tags.\n\n"
                            "INTERNAL POLICY CONTEXT:\n"
                            "---------------------\n"
                            "{context_str}\n"
                            "---------------------\n\n"
                            "REGULATION:\n"
                            "{query_str}\n\n"
                            "JSON schema (required keys):\n"
                            "{\n"
                            '  "status": "NON_COMPLIANT" | "COMPLIANT" | "INSUFFICIENT_EVIDENCE",\n'
                            '  "reason": "<concise executive summary (max 2 sentences)>",\n'
                            '  "findings": [{\n'
                            '    "source_document": "<filename>",\n'
                            '    "exact_quotation": "<verbatim policy text or None>",\n'
                            '    "regulatory_provision": "<provision evaluated>",\n'
                            '    "discrepancy": "<concise explanation>",\n'
                            '    "recommended_action": "<remediation or None>",\n'
                            '    "confidence_assessment": "<uncertainty note>"\n'
                            '  }],\n'
                            '  "recommended_action": "<overall remediation>",\n'
                            '  "limitations": "Automated screening; requires legal counsel review."\n'
                            "}\n"
                        )
                        qa_prompt_tmpl = PromptTemplate(qa_prompt_tmpl_str)

                        with st.spinner(f"Querying local model ({selected_llm}) via Ollama..."):
                            try:
                                _t_engine_start = time.perf_counter()
                                query_engine = get_compliance_query_engine(
                                    embed_model_name=selected_embed,
                                    collection_name=COLLECTION_NAME,
                                    llm_model_name=selected_llm,
                                    base_url=ollama_url,
                                )
                                _t_engine = time.perf_counter() - _t_engine_start

                                query_engine.update_prompts(
                                    {"response_synthesizer:text_qa_template": qa_prompt_tmpl}
                                )

                                _t_query_start = time.perf_counter()
                                raw_response = query_engine.query(regulation_input)
                                _t_query = time.perf_counter() - _t_query_start
                                retrieved_nodes = getattr(raw_response, 'source_nodes', [])

                            except Exception as err:
                                st.error(f"Execution error on local AI model `{html.escape(selected_llm)}`: {html.escape(str(err))}")

                        # Render Structured Report Block if response succeeded
                        if raw_response:
                            try:
                                _t_parse_start = time.perf_counter()
                                structured_res = clean_and_parse_json(raw_response.response)
                                raw_findings = structured_res.get("findings", [])
                                verified_findings = verify_finding_evidence(raw_findings, retrieved_nodes)
                                _t_parse = time.perf_counter() - _t_parse_start

                                _t_total = time.perf_counter() - _t_analysis_start

                                # Render using safe Streamlit components without raw HTML tags
                                render_compliance_report(
                                    structured_res=structured_res,
                                    verified_findings=verified_findings,
                                    selected_llm=selected_llm,
                                    selected_embed=selected_embed,
                                    active_embed_dim=active_embed_dim
                                )

                                # Persist audit record to SQLite database
                                try:
                                    saved_audit_id = audit_db.save_audit_record(
                                        regulation_text=regulation_input,
                                        status=structured_res.get("status", "INSUFFICIENT_EVIDENCE"),
                                        reason=structured_res.get("reason", ""),
                                        findings=verified_findings,
                                        recommended_action=structured_res.get("recommended_action", ""),
                                        model_used=selected_llm,
                                        embedding_model=selected_embed,
                                        vector_dim=active_embed_dim,
                                        chunks_retrieved=len(retrieved_nodes),
                                        execution_time_seconds=_t_total
                                    )
                                    st.toast(f"Audit recorded in history (#{saved_audit_id})", icon="💾")
                                except Exception as save_err:
                                    print(f"[WARN] Failed to auto-save audit record: {save_err}")

                                # Display Retrieved Evidence Chunks if available
                                if retrieved_nodes:
                                    with st.expander("📚 View Retrieved Policy Evidence Chunks", expanded=False):
                                        st.caption("Note: Similarity scores reflect vector cosine proximity across all retrieved policy chunks.")
                                        for i, node in enumerate(retrieved_nodes):
                                            score = getattr(node, 'score', None)
                                            score_str = f" (Cosine Proximity: {score:.4f})" if score is not None else ""
                                            doc_name = getattr(node.node, 'metadata', {}).get('file_name', f'Chunk {i+1}')
                                            st.markdown(f"**Document: {html.escape(doc_name)}**{score_str}:")
                                            st.text(node.get_content())

                                # Performance timing panel (collapsed by default)
                                with st.expander("⏱️ Analysis Performance Breakdown", expanded=False):
                                    st.caption(
                                        f"Engine setup: {_t_engine:.3f}s | "
                                        f"Retrieval + inference: {_t_query:.3f}s | "
                                        f"JSON parse: {_t_parse:.4f}s | "
                                        f"Total: {_t_total:.3f}s"
                                    )
                                    st.caption(
                                        f"Model: {selected_llm} | "
                                        f"keep_alive: {OLLAMA_KEEP_ALIVE} | "
                                        f"max_tokens: {OLLAMA_MAX_TOKENS} | "
                                        f"scope: All Indexed Policy Chunks ({len(retrieved_nodes)} examined) | "
                                        f"response_mode: simple_summarize"
                                    )
                            except Exception as parse_err:
                                st.warning(f"Formatting adjustment required ({parse_err}). Raw output:")
                                st.text(raw_response.response)

    with tab_history:
        render_audit_history_tab()

    with tab_health:
        render_health_score_tab()

    with tab_drift:
        render_drift_monitor_tab(
            selected_embed=selected_embed,
            selected_llm=selected_llm,
            ollama_url=ollama_url,
            active_embed_dim=active_embed_dim
        )


if __name__ == "__main__":
    main()