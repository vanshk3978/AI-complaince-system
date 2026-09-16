import os
import json
import urllib.request
import streamlit as st
import qdrant_client
from dotenv import load_dotenv

# LlamaIndex Core & Local AI imports
from llama_index.core import (
    Settings,
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    PromptTemplate
)
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore

# Load environment variables
load_dotenv()

# --- System & Local AI Configuration Defaults ---
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_LLM_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

POLICIES_DIR = "./policies"
QDRANT_DB_PATH = os.getenv("QDRANT_PATH", "./qdrant_db")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "policies")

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


# --- Core Backend & Health Check Functions ---

def initialize_directories():
    """Verify and initialize workspace directories with a default policy file."""
    os.makedirs(POLICIES_DIR, exist_ok=True)
    if not os.listdir(POLICIES_DIR):
        default_file = os.path.join(POLICIES_DIR, "data_retention_policy.txt")
        with open(default_file, "w", encoding="utf-8") as f:
            f.write(DEFAULT_POLICY_CONTENT)

def check_ollama_status(base_url: str, model_name: str) -> tuple[bool, bool, list[str]]:
    """Check if Ollama local server is reachable and if requested model is available."""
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

def check_qdrant_status() -> tuple[int, int | None]:
    """Read local Qdrant metadata and determine count of loaded vector points and vector dimension."""
    try:
        client = qdrant_client.QdrantClient(path=QDRANT_DB_PATH)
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

def clean_and_parse_json(text_response: str) -> dict:
    """Helper method to isolate and parse JSON string formats returned by local LLMs."""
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

    return json.loads(cleaned)

def run_ingestion(embedding_model_name: str, llm_model_name: str, base_url: str):
    """Parses `./policies/`, embeds text locally with HuggingFace, and saves vectors to Qdrant."""
    # Instantiated local settings
    embed_model = HuggingFaceEmbedding(model_name=embedding_model_name)
    llm = Ollama(model=llm_model_name, base_url=base_url, request_timeout=300.0)

    Settings.embed_model = embed_model
    Settings.llm = llm

    # Read files in policies directory
    reader = SimpleDirectoryReader(POLICIES_DIR)
    documents = reader.load_data()

    if not documents:
        raise ValueError("The policies directory contains no extractable files.")

    # Re-initialize local database collection safely
    client = qdrant_client.QdrantClient(path=QDRANT_DB_PATH)
    try:
        client.delete_collection(collection_name=COLLECTION_NAME)
    except Exception:
        pass  # Collection does not exist yet

    vector_store = QdrantVectorStore(client=client, collection_name=COLLECTION_NAME)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Ingest with local embedding model specified above
    VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=True
    )
    return len(documents)


# --- Custom Premium B2B CSS Stylesheet ---

def render_custom_css():
    """Inject glassmorphism layers, typography, gradient backgrounds, and SaaS assets."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
        
        /* Apply dynamic dark slate premium gradient background */
        html, body, [data-testid="stAppViewContainer"], .stApp {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            background: radial-gradient(circle at 10% 10%, #0d1527 0%, #05070d 100%) !important;
            color: #f1f5f9 !important;
        }

        /* Top Title Gradient typography */
        .saas-title {
            background: linear-gradient(135deg, #ffffff 30%, #a5b4fc 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-weight: 800;
            font-size: 38px;
            letter-spacing: -0.03em;
            margin-bottom: 5px;
        }
        
        .saas-subtitle {
            font-size: 16px;
            color: #94a3b8;
            font-weight: 400;
            margin-bottom: 25px;
        }

        /* Premium Glassmorphic Card Wrappers */
        .compliance-card {
            background: rgba(15, 23, 42, 0.45);
            backdrop-filter: blur(16px);
            -webkit-backdrop-filter: blur(16px);
            border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 16px;
            padding: 26px;
            margin-bottom: 24px;
            box-shadow: 0 10px 40px -10px rgba(0, 0, 0, 0.5);
        }

        /* Official Authority Badges */
        .badge-compliant {
            background: rgba(16, 185, 129, 0.1);
            border: 1px solid rgba(16, 185, 129, 0.35);
            color: #34d399;
            border-radius: 20px;
            padding: 6px 14px;
            font-weight: 700;
            font-size: 12px;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            box-shadow: 0 0 15px rgba(16, 185, 129, 0.05);
        }

        .badge-non-compliant {
            background: rgba(239, 68, 68, 0.1);
            border: 1px solid rgba(239, 68, 68, 0.35);
            color: #f87171;
            border-radius: 20px;
            padding: 6px 14px;
            font-weight: 700;
            font-size: 12px;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            box-shadow: 0 0 15px rgba(239, 68, 68, 0.05);
        }

        /* Customize Streamlit Interactive Buttons */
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

        /* Persistent Sidebar Styles overrides */
        [data-testid="stSidebar"] {
            background-color: #050811 !important;
            border-right: 1px solid rgba(255, 255, 255, 0.05) !important;
        }

        [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
            font-family: 'Plus Jakarta Sans', sans-serif !important;
            font-weight: 700;
        }

        /* Customize text inputs / textareas */
        textarea, input {
            background-color: rgba(10, 15, 30, 0.6) !important;
            border: 1px solid rgba(255, 255, 255, 0.08) !important;
            color: #e2e8f0 !important;
            border-radius: 10px !important;
            font-size: 14px !important;
        }

        textarea:focus, input:focus {
            border-color: #6366f1 !important;
            box-shadow: 0 0 0 1px #6366f1 !important;
        }

        /* Metric design */
        .metric-container {
            background: rgba(255, 255, 255, 0.02);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 16px;
            text-align: center;
            margin-top: 15px;
        }
        .metric-val {
            font-size: 26px;
            font-weight: 800;
            color: #a5b4fc;
        }
        .metric-lbl {
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            color: #64748b;
            margin-top: 5px;
        }
        
        /* Modern Sidebar Badge list */
        .file-badge {
            background-color: rgba(255, 255, 255, 0.03);
            border: 1px solid rgba(255, 255, 255, 0.06);
            border-radius: 6px;
            padding: 5px 10px;
            font-size: 12px;
            color: #94a3b8;
            margin-bottom: 6px;
            display: flex;
            align-items: center;
            gap: 8px;
        }

        /* Status Check List Items */
        .status-item-ok {
            color: #34d399;
            font-size: 12px;
            margin-bottom: 4px;
        }
        .status-item-warn {
            color: #fbbf24;
            font-size: 12px;
            margin-bottom: 4px;
        }
        .status-item-err {
            color: #f87171;
            font-size: 12px;
            margin-bottom: 4px;
        }
        </style>
        """,
        unsafe_allow_html=True
    )


# --- UI Execution Wrapper ---

def main():
    # Initialize UI
    initialize_directories()
    render_custom_css()

    # Sidebar Construction
    with st.sidebar:
        st.markdown("<h2 style='color:#ffffff; margin-bottom: 10px;'>⚙️ Compliance System</h2>", unsafe_allow_html=True)
        st.markdown("<p style='color:#64748b; font-size:13px;'>Fully Local AI Pipeline (Ollama + Local Embeddings + Qdrant).</p>", unsafe_allow_html=True)
        
        st.markdown("<hr style='border-color:rgba(255,255,255,0.05); margin: 15px 0;'>", unsafe_allow_html=True)
        st.markdown("<h3 style='color:#ffffff; font-size:16px;'>🤖 Model Configurations</h3>", unsafe_allow_html=True)
        
        ollama_url = st.text_input("Ollama Base URL", value=OLLAMA_BASE_URL, key="ollama_base_url")
        selected_llm = st.text_input("Primary LLM Model ID", value=DEFAULT_LLM_MODEL, key="llm_model_local")
        selected_embed = st.text_input("Embedding Model ID", value=DEFAULT_EMBEDDING_MODEL, key="embed_model_local")

        # Local System Status Check
        st.markdown("<hr style='border-color:rgba(255,255,255,0.05); margin: 15px 0;'>", unsafe_allow_html=True)
        st.markdown("<h3 style='color:#ffffff; font-size:16px;'>💻 Local AI Status</h3>", unsafe_allow_html=True)

        ollama_reachable, model_available, available_models = check_ollama_status(ollama_url, selected_llm)
        indexed_points, vector_dim = check_qdrant_status()

        if ollama_reachable:
            st.markdown(f"<div class='status-item-ok'>✓ Ollama connected ({ollama_url})</div>", unsafe_allow_html=True)
        else:
            st.markdown(f"<div class='status-item-err'>❌ Ollama unreachable at {ollama_url}</div>", unsafe_allow_html=True)

        if model_available:
            st.markdown(f"<div class='status-item-ok'>✓ Local model available ({selected_llm})</div>", unsafe_allow_html=True)
        elif ollama_reachable:
            st.markdown(f"<div class='status-item-warn'>⚠️ Model '{selected_llm}' not found. Installed: {', '.join(available_models) if available_models else 'None'}</div>", unsafe_allow_html=True)

        st.markdown(f"<div class='status-item-ok'>✓ Local embeddings active ({selected_embed})</div>", unsafe_allow_html=True)
        
        if indexed_points > 0:
            st.markdown(f"<div class='status-item-ok'>✓ Qdrant connected ({indexed_points} points)</div>", unsafe_allow_html=True)
        else:
            st.markdown("<div class='status-item-warn'>⚠️ Qdrant index empty</div>", unsafe_allow_html=True)

        st.markdown("<hr style='border-color:rgba(255,255,255,0.05); margin: 20px 0;'>", unsafe_allow_html=True)
        st.markdown("<h3 style='color:#ffffff; font-size:16px;'>📁 Policy Ingestion</h3>", unsafe_allow_html=True)
        
        uploaded_files = st.file_uploader(
            "Load regulatory guidelines", 
            type=["pdf", "txt", "md"], 
            accept_multiple_files=True,
            label_visibility="collapsed"
        )
        
        if uploaded_files:
            for uploaded_file in uploaded_files:
                file_path = os.path.join(POLICIES_DIR, uploaded_file.name)
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
            st.toast(f"Staged {len(uploaded_files)} files locally.", icon="📥")
            
        st.markdown("<p style='color:#94a3b8; font-size:12px; margin-top:10px;'>Files queued for indexing:</p>", unsafe_allow_html=True)
        for idx, filename in enumerate(os.listdir(POLICIES_DIR)):
            st.markdown(f"<div class='file-badge'>📄 {filename}</div>", unsafe_allow_html=True)
            
        # Rebuild vector pipeline trigger
        st.write("")
        if st.button("🔄 Rebuild Vector Index"):
            if not ollama_reachable:
                st.error("Ollama local service is unavailable. Please start Ollama and try again.")
            else:
                with st.spinner("Compiling embeddings with local model and building Qdrant index..."):
                    try:
                        num_docs = run_ingestion(selected_embed, selected_llm, ollama_url)
                        st.success(f"Local index built! Loaded {num_docs} source documents.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Ingestion failed: {e}")

        # Vector storage health indicator
        st.markdown(
            f"""
            <div class='metric-container'>
                <div class='metric-val'>{indexed_points}</div>
                <div class='metric-lbl'>Stored Vector Embeddings</div>
            </div>
            """, 
            unsafe_allow_html=True
        )

    # Main Body Panel Construction
    st.markdown('<h1 class="saas-title">🛡️ AI Compliance & Policy Drift Monitor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="saas-subtitle">Enterprise-grade local compliance checking powered by Ollama & Qdrant.</p>', unsafe_allow_html=True)

    col_left, col_right = st.columns([1, 1], gap="large")

    with col_left:
        st.markdown("<h3 style='color:#ffffff; margin-bottom: 5px;'>⚖️ Regulatory Input</h3>", unsafe_allow_html=True)
        st.markdown("<p style='color:#64748b; font-size: 13px; margin-bottom: 15px;'>Enter or paste updated jurisdictional law updates below:</p>", unsafe_allow_html=True)
        regulation_input = st.text_area(
            "Regulatory Text Input Box", 
            value=DEFAULT_MOCK_REGULATION, 
            height=380,
            label_visibility="collapsed"
        )

    with col_right:
        st.markdown("<h3 style='color:#ffffff; margin-bottom: 5px;'>🔍 Audit Orchestration</h3>", unsafe_allow_html=True)
        st.markdown("<p style='color:#64748b; font-size: 13px; margin-bottom: 15px;'>Verify compatibility between your internal policies and regulations:</p>", unsafe_allow_html=True)
        st.write("")
        st.write("")
        
        # Check index readiness
        if indexed_points == 0:
            st.markdown(
                """
                <div class='compliance-card' style='border-color: rgba(245, 158, 11, 0.3); background-color: rgba(245, 158, 11, 0.02);'>
                    <strong style='color:#f59e0b;'>⚠️ Database Empty</strong>
                    <p style='color:#cbd5e1; font-size:14px; margin-top:5px;'>Please click 'Rebuild Vector Index' in the left sidebar to generate local vector embeddings for your policy files.</p>
                </div>
                """, 
                unsafe_allow_html=True
            )
            run_analysis = st.button("Run Compliance Analysis", disabled=True)
        elif not ollama_reachable:
            st.markdown(
                f"""
                <div class='compliance-card' style='border-color: rgba(239, 68, 68, 0.3); background-color: rgba(239, 68, 68, 0.02);'>
                    <strong style='color:#f87171;'>🚨 Ollama Offline</strong>
                    <p style='color:#cbd5e1; font-size:14px; margin-top:5px;'>Local AI service is unavailable. Please start Ollama at <code>{ollama_url}</code>.</p>
                </div>
                """, 
                unsafe_allow_html=True
            )
            run_analysis = st.button("Run Compliance Analysis", disabled=True)
        elif not model_available:
            st.markdown(
                f"""
                <div class='compliance-card' style='border-color: rgba(245, 158, 11, 0.3); background-color: rgba(245, 158, 11, 0.02);'>
                    <strong style='color:#f59e0b;'>⚠️ Model Not Installed</strong>
                    <p style='color:#cbd5e1; font-size:14px; margin-top:5px;'>The configured Ollama model <code>{selected_llm}</code> is not pulled in Ollama. Run <code>ollama pull {selected_llm}</code> in your terminal or choose an installed model: {', '.join(available_models)}.</p>
                </div>
                """, 
                unsafe_allow_html=True
            )
            run_analysis = st.button("Run Compliance Analysis", disabled=True)
        else:
            run_analysis = st.button("Run Compliance Analysis", type="primary")

        st.markdown("<hr style='border-color:rgba(255,255,255,0.05); margin: 25px 0;'>", unsafe_allow_html=True)

        # Execution Sequence
        if run_analysis:
            if not regulation_input.strip():
                st.error("No regulatory constraints entered.")
            else:
                raw_response = None
                retrieved_nodes = []

                qa_prompt_tmpl_str = (
                    "You are an analytical compliance monitoring program.\n"
                    "Your objective is to compare the newly passed regulation with the snippets of our 'Internal Policy Context' provided.\n\n"
                    "INTERNAL POLICY CONTEXT:\n"
                    "---------------------\n"
                    "{context_str}\n"
                    "---------------------\n\n"
                    "NEWLY PASSED REGULATION:\n"
                    "{query_str}\n\n"
                    "Analyze policy drift. You must return your analysis as a strictly-formatted JSON object with exactly the keys listed below. Do not output markdown block wrappers (like ```json), thinking tags, or prose outside of the raw JSON itself.\n\n"
                    "Required JSON Format:\n"
                    "{{\n"
                    '  "status": "NON_COMPLIANT" or "COMPLIANT",\n'
                    '  "conflicting_text": "Insert the exact phrasing/sentences from the Internal Policy Context that violates or falls short of the new regulation. If there is no conflict, write \'None\'.",\n'
                    '  "reason": "Provide a precise and detailed explanation of why the internal policy is non-compliant or how it complies.",\n'
                    '  "recommended_action": "Provide specific, actionable rewording or changes required in the internal policy to align with the new regulation. If compliant, write \'None\'."\n'
                    "}}\n"
                )
                qa_prompt_tmpl = PromptTemplate(qa_prompt_tmpl_str)

                with st.spinner(f"Querying local model ({selected_llm}) via Ollama..."):
                    try:
                        # 1. Instantiate local LLM and embedding models
                        Settings.llm = Ollama(model=selected_llm, base_url=ollama_url, request_timeout=300.0)
                        Settings.embed_model = HuggingFaceEmbedding(model_name=selected_embed)
                        
                        # 2. Open Qdrant vector store
                        client = qdrant_client.QdrantClient(path=QDRANT_DB_PATH)
                        vector_store = QdrantVectorStore(client=client, collection_name=COLLECTION_NAME)
                        index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
                        
                        query_engine = index.as_query_engine(similarity_top_k=3)
                        query_engine.update_prompts({"response_synthesizer:text_qa_template": qa_prompt_tmpl})
                        
                        raw_response = query_engine.query(regulation_input)
                        retrieved_nodes = getattr(raw_response, 'source_nodes', [])
                        
                    except Exception as err:
                        st.error(f"Execution error on local AI model `{selected_llm}`: {err}")

                # Render Structured HTML Report Block if response succeeded
                if raw_response:
                    try:
                        structured_res = clean_and_parse_json(raw_response.response)
                        status = structured_res.get("status", "NON_COMPLIANT")
                        
                        if status == "NON_COMPLIANT":
                            badge_html = '<span class="badge-non-compliant">⚠️ Non-Compliant</span>'
                        else:
                            badge_html = '<span class="badge-compliant">✅ Compliant</span>'
                            
                        st.markdown(
                            f"""
                            <div class="compliance-card">
                                <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom: 24px;">
                                    <h4 style="color:#ffffff; margin:0; font-size:18px; font-weight:700;">Audit Verdict</h4>
                                    {badge_html}
                                </div>
                                <div style="margin-bottom:20px;">
                                    <strong style="color:#818cf8; font-size:12px; text-transform:uppercase; letter-spacing:0.05em;">Compliance Audit Findings</strong>
                                    <p style="color:#94a3b8; font-size:14px; line-height:1.6; margin-top:6px; margin-bottom:0;">{structured_res.get('reason', 'N/A')}</p>
                                </div>
                                <hr style="border-color:rgba(255,255,255,0.05); margin:18px 0;">
                                <div style="margin-bottom:20px;">
                                    <strong style="color:#f87171; font-size:12px; text-transform:uppercase; letter-spacing:0.05em;">Flagged Policy Text</strong>
                                    <p style="color:#cbd5e1; background-color:rgba(239, 68, 68, 0.04); border-left:3px solid #ef4444; padding:10px 14px; margin-top:6px; border-radius:6px; font-size:13px; font-style:italic; line-height:1.5; margin-bottom:0;">
                                        "{structured_res.get('conflicting_text', 'None')}"
                                    </p>
                                </div>
                                <div style="margin-bottom:20px;">
                                    <strong style="color:#34d399; font-size:12px; text-transform:uppercase; letter-spacing:0.05em;">Remediation Prescription</strong>
                                    <p style="color:#cbd5e1; background-color:rgba(16, 185, 129, 0.04); border-left:3px solid #10b981; padding:10px 14px; margin-top:6px; border-radius:6px; font-size:13px; font-weight:500; line-height:1.5; margin-bottom:0;">
                                        {structured_res.get('recommended_action', 'None')}
                                    </p>
                                </div>
                                <hr style="border-color:rgba(255,255,255,0.05); margin:18px 0;">
                                <div>
                                    <span style="color:#64748b; font-size:11px; text-transform:uppercase; letter-spacing:0.05em;">Local Engine: {selected_llm} | Embedding: {selected_embed}</span>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                        # Display Retrieved Evidence Chunks if available
                        if retrieved_nodes:
                            with st.expander("📚 View Retrieved Policy Evidence Chunks", expanded=False):
                                for i, node in enumerate(retrieved_nodes):
                                    score = getattr(node, 'score', None)
                                    score_str = f" (Similarity: {score:.4f})" if score is not None else ""
                                    st.markdown(f"**Chunk {i+1}**{score_str}:")
                                    st.text(node.get_content())
                        
                    except (json.JSONDecodeError, KeyError) as parse_err:
                        st.warning(f"Local model output required raw formatting adjustment ({parse_err}). Raw output:")
                        st.text(raw_response.response)


if __name__ == "__main__":
    main()