import os
import json
import streamlit as st
import qdrant_client
from dotenv import load_dotenv

# LlamaIndex Core & Google GenAI imports
from llama_index.core import (
    Settings,
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    PromptTemplate
)
from llama_index.llms.google_genai import GoogleGenAI
from llama_index.embeddings.google_genai import GoogleGenAIEmbedding
from llama_index.vector_stores.qdrant import QdrantVectorStore

# Load environment variables (such as GOOGLE_API_KEY)
load_dotenv()

# --- System & Stable Model Constants (2026 Resilient Defaults) ---
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-2"
DEFAULT_LLM_MODEL = "gemini-2.5-flash"

POLICIES_DIR = "./policies"
QDRANT_DB_PATH = "./qdrant_db"
COLLECTION_NAME = "policies"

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


# --- Core Backend & Ingestion Logic ---

def initialize_directories():
    """Verify and initialize workspace directories with a default policy file."""
    os.makedirs(POLICIES_DIR, exist_ok=True)
    if not os.listdir(POLICIES_DIR):
        default_file = os.path.join(POLICIES_DIR, "data_retention_policy.txt")
        with open(default_file, "w", encoding="utf-8") as f:
            f.write(DEFAULT_POLICY_CONTENT)

def clean_and_parse_json(text_response: str) -> dict:
    """Helper method to isolate and parse JSON string formats returned by LLMs."""
    cleaned = text_response.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()
    return json.loads(cleaned)

def check_qdrant_status() -> int:
    """Read local vector storage metadata and determine count of loaded vector points."""
    try:
        client = qdrant_client.QdrantClient(path=QDRANT_DB_PATH)
        collection_info = client.get_collection(collection_name=COLLECTION_NAME)
        return collection_info.points_count
    except Exception:
        return 0

def run_ingestion(api_key: str, embedding_model_name: str, llm_model_name: str):
    """Parses `./policies/`, embeds text with Gemini, and saves vectors to Qdrant."""
    # Ensure standard global model configurations are instantiated
    Settings.llm = GoogleGenAI(model=llm_model_name, api_key=api_key)
    Settings.embed_model = GoogleGenAIEmbedding(model_name=embedding_model_name, api_key=api_key)
    
    # Read files in policies directory
    reader = SimpleDirectoryReader(POLICIES_DIR)
    documents = reader.load_data()
    
    if not documents:
        raise ValueError("The policies directory contains no extractable files.")

    # Re-initialize local database collection
    client = qdrant_client.QdrantClient(path=QDRANT_DB_PATH)
    try:
        client.delete_collection(collection_name=COLLECTION_NAME)
    except Exception:
        pass  # Collection does not exist yet

    vector_store = QdrantVectorStore(client=client, collection_name=COLLECTION_NAME)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    # Ingest with embedding models specified above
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
        </style>
        """,
        unsafe_allow_html=True
    )


# --- UI Execution Wrapper ---

def main():
    # Initialize UI
    initialize_directories()
    render_custom_css()

    # Read API Key
    api_key_from_env = os.getenv("GOOGLE_API_KEY", "")

    # Sidebar Construction
    with st.sidebar:
        st.markdown("<h2 style='color:#ffffff; margin-bottom: 10px;'>⚙️ Compliance System</h2>", unsafe_allow_html=True)
        st.markdown("<p style='color:#64748b; font-size:13px;'>Configure enterprise database instances and RAG properties.</p>", unsafe_allow_html=True)
        
        # API verification input
        if not api_key_from_env:
            user_api_key = st.text_input("Enter Gemini API Key:", type="password")
            active_key = user_api_key
        else:
            st.markdown(
                """
                <div class='file-badge' style='border-color: rgba(52, 211, 153, 0.2); background-color: rgba(52, 211, 153, 0.02);'>
                    <span style='color:#34d399;'>🔑</span> <span style='color:#cbd5e1;'>Key Active via environment</span>
                </div>
                """, 
                unsafe_allow_html=True
            )
            active_key = api_key_from_env

        st.markdown("<hr style='border-color:rgba(255,255,255,0.05); margin: 15px 0;'>", unsafe_allow_html=True)
        st.markdown("<h3 style='color:#ffffff; font-size:16px;'>🤖 Model Configurations</h3>", unsafe_allow_html=True)
        
        selected_llm = st.text_input("Primary LLM Model ID", value=DEFAULT_LLM_MODEL, key="llm_model_v3")
        selected_embed = st.text_input("Embedding Model ID", value=DEFAULT_EMBEDDING_MODEL, key="embed_model_v3")
            
        st.markdown("<hr style='border-color:rgba(255,255,255,0.05); margin: 20px 0;'>", unsafe_allow_html=True)
        st.markdown("<h3 style='color:#ffffff; font-size:16px;'>📁 Policy Ingestion</h3>", unsafe_allow_html=True)
        
        uploaded_files = st.file_uploader(
            "Load regulatory guidelines", 
            type=["pdf", "txt"], 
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
            if not active_key:
                st.error("Authentication required. Set a valid API Key.")
            else:
                with st.spinner("Compiling embeddings and building local index..."):
                    try:
                        num_docs = run_ingestion(active_key, selected_embed, selected_llm)
                        st.success(f"Index built. Loaded {num_docs} source documents.")
                    except Exception as e:
                        st.error(f"Ingestion crashed: {e}")

        # Vector storage health indicator
        indexed_points = check_qdrant_status()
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
    st.markdown('<p class="saas-subtitle">Enterprise-grade compliance checking for corporate policy documents and incoming regulatory mandates.</p>', unsafe_allow_html=True)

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
        st.markdown("<p style='color:#64748b; font-size: 13px; margin-bottom: 15px;'>Verify compatibility between your policies and the inputs:</p>", unsafe_allow_html=True)
        st.write("")
        st.write("")
        
        # Check index readiness
        if indexed_points == 0:
            st.markdown(
                """
                <div class='compliance-card' style='border-color: rgba(245, 158, 11, 0.3); background-color: rgba(245, 158, 11, 0.02);'>
                    <strong style='color:#f59e0b;'>⚠️ Database Empty</strong>
                    <p style='color:#cbd5e1; font-size:14px; margin-top:5px;'>Please upload policies and trigger 'Rebuild Vector Index' in the left-side management panel to instantiate the vector DB.</p>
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
            if not active_key:
                st.error("API authentication token missing. Enter a valid key to configure model sessions.")
            elif not regulation_input.strip():
                st.error("No regulatory constraints entered.")
            else:
                # List of fallback models designed to bypass temporary 503 capacity errors
                model_run_queue = [selected_llm, "gemini-2.5-flash-lite", "gemini-3.1-flash-lite"]
                raw_response = None
                active_model_used = None

                # Create Prompt Template
                qa_prompt_tmpl_str = (
                    "You are an analytical compliance monitoring program.\n"
                    "Your objective is to compare the regulatory updates with the snippets of our 'Internal Policy Context' provided.\n\n"
                    "INTERNAL POLICY CONTEXT:\n"
                    "---------------------\n"
                    "{context_str}\n"
                    "---------------------\n\n"
                    "NEWLY PASSED REGULATION:\n"
                    "{query_str}\n\n"
                    "Analyze policy drift. You must return your analysis as a strictly-formatted JSON object with exactly the keys listed below. Do not output markdown block wrappers (like ```json), notes, or standard metadata outside of the raw output itself.\n\n"
                    "Required JSON Keys:\n"
                    "{{\n"
                    '  "status": "NON_COMPLIANT" or "COMPLIANT",\n'
                    '  "conflicting_text": "Insert the exact phrasing/sentences from the Internal Policy Context that violates or falls short of the new regulation. If there is no conflict, write \'None\'.",\n'
                    '  "reason": "Provide a precise and detailed explanation of why the internal policy is non-compliant or how it complies.",\n'
                    '  "recommended_action": "Provide specific, actionable rewording or changes required in the internal policy to align with the new regulation. If compliant, write \'None\'."\n'
                    "}}\n"
                )
                qa_prompt_tmpl = PromptTemplate(qa_prompt_tmpl_str)

                # Attempt execution across the fallback chain
                for current_model in model_run_queue:
                    with st.spinner(f"Querying model: {current_model}..."):
                        try:
                            # 1. Initialize setting models dynamically
                            Settings.llm = GoogleGenAI(model=current_model, api_key=active_key)
                            Settings.embed_model = GoogleGenAIEmbedding(model_name=selected_embed, api_key=active_key)
                            
                            # 2. Open index and run matching
                            client = qdrant_client.QdrantClient(path=QDRANT_DB_PATH)
                            vector_store = QdrantVectorStore(client=client, collection_name=COLLECTION_NAME)
                            index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
                            
                            query_engine = index.as_query_engine(similarity_top_k=3)
                            query_engine.update_prompts({"response_synthesizer:text_qa_template": qa_prompt_tmpl})
                            
                            raw_response = query_engine.query(regulation_input)
                            active_model_used = current_model
                            break  # Success! Break the loop.
                            
                        except Exception as err:
                            err_msg = str(err)
                            if "503" in err_msg or "UNAVAILABLE" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
                                st.warning(f"⚠️ `{current_model}` is congested. Routing request to next fallback cluster...")
                                continue
                            else:
                                st.error(f"Execution Error on model `{current_model}`: {err}")
                                break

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
                                    <p style="color:#94a3b8; font-size:14px; line-height:1.6; margin-top:6px; margin-bottom:0;">{structured_res.get('reason')}</p>
                                </div>
                                <hr style="border-color:rgba(255,255,255,0.05); margin:18px 0;">
                                <div style="margin-bottom:20px;">
                                    <strong style="color:#f87171; font-size:12px; text-transform:uppercase; letter-spacing:0.05em;">Flagged Policy Text</strong>
                                    <p style="color:#cbd5e1; background-color:rgba(239, 68, 68, 0.04); border-left:3px solid #ef4444; padding:10px 14px; margin-top:6px; border-radius:6px; font-size:13px; font-style:italic; line-height:1.5; margin-bottom:0;">
                                        "{structured_res.get('conflicting_text')}"
                                    </p>
                                </div>
                                <div style="margin-bottom:20px;">
                                    <strong style="color:#34d399; font-size:12px; text-transform:uppercase; letter-spacing:0.05em;">Remediation Prescription</strong>
                                    <p style="color:#cbd5e1; background-color:rgba(16, 185, 129, 0.04); border-left:3px solid #10b981; padding:10px 14px; margin-top:6px; border-radius:6px; font-size:13px; font-weight:500; line-height:1.5; margin-bottom:0;">
                                        {structured_res.get('recommended_action')}
                                    </p>
                                </div>
                                <hr style="border-color:rgba(255,255,255,0.05); margin:18px 0;">
                                <div>
                                    <span style="color:#64748b; font-size:11px; text-transform:uppercase; letter-spacing:0.05em;">Engine Cluster: {active_model_used}</span>
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                        
                    except (json.JSONDecodeError, KeyError):
                        st.warning("Structured parser output evaluation error. Fallback raw text formatting applied below:")
                        st.text(raw_response.response)
                else:
                    st.error("🚨 All active Google Gemini compute clusters are currently experiencing high server loads. Please retry in a few moments.")


if __name__ == "__main__":
    main()