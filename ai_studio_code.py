"""AI Compliance & Policy Drift Monitor — Consolidated Streamlit Application.

Streamlined 3-Workspace Architecture powered by modular backend engines:
1. Tab 1: Unified Compliance Audit Engine (Single Text, Multi-Clause, Single/Multi-PDF & Preset Suites)
2. Tab 2: Compliance Intelligence Dashboard (Health Score, High-Risk Policy Matrix, Audit History & Unified Exports)
3. Tab 3: Regulatory Change & Policy Drift Analysis (Emerging Benchmarks, Full-Suite Drift Scan & Impact Tracking)

100% offline local AI stack: Ollama + HuggingFace Embeddings + Local Qdrant + SQLite + ReportLab.
"""

import os
import html
from datetime import datetime
from typing import Any, Dict, List, Optional

import qdrant_client
import streamlit as st
from dotenv import load_dotenv
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.qdrant import QdrantVectorStore

import audit_db
import compliance_core
from compliance_core import (
    COMPLIANCE_PROMPT_TEMPLATE,
    ComplianceAuditEngine,
    PolicyRetrievalEngine,
    clean_and_parse_json,
    extract_text_from_file,
    format_file_size,
    prepare_regulatory_items,
    sanitize_filename,
    summarize_evidence_quality,
    verify_finding_evidence,
)

# Load environment variables
load_dotenv()

# --- System & Local AI Configuration Defaults ---
OLLAMA_BASE_URL = compliance_core.DEFAULT_OLLAMA_BASE_URL
DEFAULT_LLM_MODEL = compliance_core.DEFAULT_LLM_MODEL
DEFAULT_EMBEDDING_MODEL = compliance_core.DEFAULT_EMBEDDING_MODEL

POLICIES_DIR = compliance_core.DEFAULT_POLICIES_DIR
QDRANT_DB_PATH = compliance_core.DEFAULT_QDRANT_DB_PATH
COLLECTION_NAME = compliance_core.DEFAULT_COLLECTION_NAME
INDEX_METADATA_FILE = os.path.join(QDRANT_DB_PATH, "index_metadata.json")

OLLAMA_KEEP_ALIVE = compliance_core.OLLAMA_KEEP_ALIVE
OLLAMA_MAX_TOKENS = compliance_core.OLLAMA_MAX_TOKENS

# Unified canonical benchmarks exposed for compatibility & direct UI use
DRIFT_PRESETS = compliance_core.get_drift_presets()
BATCH_REGULATION_SUITES = compliance_core.get_batch_suites()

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


# --- Backward-Compatible Backend & Cache Facades ---

def initialize_directories():
    """Verify and initialize workspace directories with default policy content and audit DB."""
    os.makedirs(POLICIES_DIR, exist_ok=True)
    os.makedirs(QDRANT_DB_PATH, exist_ok=True)
    if not os.listdir(POLICIES_DIR):
        default_file = os.path.join(POLICIES_DIR, "data_retention_policy.txt")
        with open(default_file, "w", encoding="utf-8") as f:
            f.write(DEFAULT_POLICY_CONTENT)
    try:
        audit_db.init_audit_db()
        audit_db.seed_mock_history_if_empty()
    except Exception as err:
        print(f"[WARN] Failed to initialize audit database: {err}")


def load_index_metadata() -> Optional[dict]:
    """Read persistent index metadata file from active Qdrant directory."""
    return compliance_core.load_index_metadata(metadata_file=INDEX_METADATA_FILE)


def save_index_metadata(model_name: str, vector_dim: int, doc_count: int, documents: List[str]):
    """Persist index metadata containing model ID, vector dimensions, and indexed documents."""
    compliance_core.save_index_metadata(
        model_name=model_name,
        vector_dim=vector_dim,
        doc_count=doc_count,
        documents=documents,
        qdrant_db_path=QDRANT_DB_PATH,
        metadata_file=INDEX_METADATA_FILE,
        collection_name=COLLECTION_NAME,
    )


@st.cache_data(ttl=30, show_spinner=False)
def check_ollama_status(base_url: str, model_name: str) -> tuple[bool, bool, list[str]]:
    """Cached Ollama health & installed model check (30s TTL)."""
    return compliance_core.probe_ollama_status(base_url, model_name)


@st.cache_resource
def get_qdrant_client() -> qdrant_client.QdrantClient:
    """Singleton local Qdrant client preventing Windows file lock contention."""
    return qdrant_client.QdrantClient(path=QDRANT_DB_PATH)


@st.cache_data(ttl=10, show_spinner=False)
def check_qdrant_status() -> tuple[int, int | None]:
    """Cached local Qdrant collection point count and vector dimension probe."""
    return compliance_core.probe_qdrant_status(get_qdrant_client(), COLLECTION_NAME)


@st.cache_resource(show_spinner=False)
def validate_and_load_embedding_model(model_name: str) -> tuple[HuggingFaceEmbedding | None, int | None, str | None]:
    """Load, validate, and cache local HuggingFace embedding model."""
    return compliance_core.load_embedding_model_uncached(model_name)


def check_index_compatibility(selected_embed_model: str, expected_dim: int | None) -> tuple[bool, str, dict | None]:
    """Verify active embedding model alignment against stored Qdrant collection metadata."""
    points_count, vector_size = check_qdrant_status()
    return compliance_core.verify_index_compatibility(
        points_count=points_count,
        vector_size=vector_size,
        selected_embed_model=selected_embed_model,
        expected_dim=expected_dim,
        metadata_file=INDEX_METADATA_FILE,
    )


def safe_reset_collection(client, collection_name: str):
    """Release Windows SQLite handles and safely reset Qdrant collection."""
    compliance_core.safe_reset_collection(client, collection_name, qdrant_db_path=QDRANT_DB_PATH)


def run_ingestion(embedding_model_name: str, llm_model_name: str, base_url: str) -> tuple[int, list[str]]:
    """Chunk internal policies (512/64), embed locally, and rebuild Qdrant collection."""
    embed_model, vec_dim, err = validate_and_load_embedding_model(embedding_model_name)
    if err or embed_model is None:
        raise ValueError(f"Embedding model initialization failed: {err}")

    llm = get_ollama_llm(llm_model_name, base_url)
    return PolicyRetrievalEngine.ingest_policies(
        policies_dir=POLICIES_DIR,
        qdrant_client_inst=get_qdrant_client(),
        collection_name=COLLECTION_NAME,
        embed_model=embed_model,
        embed_model_name=embedding_model_name,
        vec_dim=vec_dim or 384,
        llm_model_inst=llm,
        qdrant_db_path=QDRANT_DB_PATH,
        metadata_file=INDEX_METADATA_FILE,
    )


@st.cache_resource(show_spinner=False)
def get_ollama_llm(model_name: str, base_url: str) -> Ollama:
    """Return cached deterministic Ollama LLM configured for JSON throughput."""
    return compliance_core.build_ollama_llm(model_name, base_url)


@st.cache_resource(show_spinner=False)
def get_compliance_index(embed_model_name: str, collection_name: str) -> VectorStoreIndex:
    """Build and cache VectorStoreIndex bound to singleton Qdrant storage."""
    embed_model, _, err = validate_and_load_embedding_model(embed_model_name)
    if err or embed_model is None:
        raise ValueError(f"Embedding model failed: {err}")

    Settings.embed_model = embed_model
    vector_store = QdrantVectorStore(client=get_qdrant_client(), collection_name=collection_name)
    return VectorStoreIndex.from_vector_store(vector_store=vector_store)


@st.cache_resource(show_spinner=False)
def get_compliance_query_engine(
    embed_model_name: str,
    collection_name: str,
    llm_model_name: str,
    base_url: str,
    similarity_top_k: int | None = None,
):
    """Cached full-corpus LlamaIndex query engine (maintained for API compatibility)."""
    index = get_compliance_index(embed_model_name, collection_name)
    llm = get_ollama_llm(llm_model_name, base_url)
    Settings.llm = llm

    points_count, _ = check_qdrant_status()
    effective_k = similarity_top_k if (similarity_top_k and similarity_top_k > 0) else max(points_count, 100)
    query_engine = index.as_query_engine(
        similarity_top_k=effective_k,
        response_mode=ResponseMode.SIMPLE_SUMMARIZE,
    )
    query_engine.update_prompts({"response_synthesizer:text_qa_template": COMPLIANCE_PROMPT_TEMPLATE})
    return query_engine


# --- Adaptive Dark/Light Theme & Glassmorphic SaaS Styling ---

def sync_theme_bridge():
    """Observe Streamlit computed theme (Light vs Dark) and bind [data-theme] dynamically."""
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
                    if (cs.colorScheme === 'light') {
                        theme = 'light';
                    } else if (cs.colorScheme === 'dark') {
                        theme = 'dark';
                    } else {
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
            document.addEventListener('click', () => {
                setTimeout(updateActiveTheme, 50);
                setTimeout(updateActiveTheme, 200);
            });
            if (!window.__stThemeSyncActive) {
                window.__stThemeSyncActive = true;
                setInterval(updateActiveTheme, 200);
            }
        })();
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def render_custom_css():
    """Inject glassmorphism design tokens supporting Light and Dark themes."""
    st.markdown(
        """
        <style>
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

        html, body, [data-testid="stAppViewContainer"], .stApp {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif !important;
            background: var(--bg-gradient) !important;
            color: var(--text-primary) !important;
            transition: background 0.25s ease, color 0.25s ease;
        }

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

        .theme-heading-h2 {
            color: var(--text-primary) !important;
            font-weight: 700;
            margin-bottom: 10px;
        }

        .theme-heading-h3 {
            color: var(--text-primary) !important;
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

        [data-testid="stSidebar"] {
            background-color: var(--bg-sidebar) !important;
            border-right: 1px solid var(--card-border) !important;
            transition: background-color 0.25s ease;
        }

        [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {
            font-weight: 700;
            color: var(--text-primary) !important;
        }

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

        .metric-container {
            background: var(--card-bg);
            border: 1px solid var(--card-border);
            border-radius: 12px;
            padding: 16px;
            text-align: center;
            margin-top: 15px;
            box-shadow: var(--card-shadow);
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

        .status-item-ok { color: #10b981; font-size: 12px; margin-bottom: 4px; font-weight: 500; }
        .status-item-warn { color: #f59e0b; font-size: 12px; margin-bottom: 4px; font-weight: 500; }
        .status-item-err { color: #ef4444; font-size: 12px; margin-bottom: 4px; font-weight: 500; }
        </style>
        """,
        unsafe_allow_html=True,
    )


# --- Shared UI Helpers (Readiness Guard, Unified Export Bar & Evidence Report) ---

def check_and_render_readiness(
    indexed_points: int,
    is_index_compatible: bool,
    compat_msg: str,
    ollama_reachable: bool,
    ollama_url: str,
    model_available: bool,
    selected_llm: str,
    embed_err: Optional[str],
) -> bool:
    """Validate system readiness once and display actionable diagnostic cards when blocked."""
    if indexed_points == 0:
        st.markdown(
            """
            <div class='compliance-card' style='border-color: rgba(245, 158, 11, 0.4);'>
                <strong style='color:#f59e0b;'>⚠️ Database Empty</strong>
                <p style='color:var(--text-secondary); font-size:14px; margin-top:5px;'>Please click 'Rebuild Vector Index' in the left sidebar to index your policy files.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return False
    if not is_index_compatible:
        st.markdown(
            f"""
            <div class='compliance-card' style='border-color: rgba(245, 158, 11, 0.4);'>
                <strong style='color:#f59e0b;'>⚠️ Index Incompatible</strong>
                <p style='color:var(--text-secondary); font-size:14px; margin-top:5px;'>{html.escape(compat_msg)}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return False
    if not ollama_reachable:
        st.markdown(
            f"""
            <div class='compliance-card' style='border-color: rgba(239, 68, 68, 0.4);'>
                <strong style='color:#ef4444;'>🚨 Ollama Offline</strong>
                <p style='color:var(--text-secondary); font-size:14px; margin-top:5px;'>Local AI service unavailable at <code>{html.escape(ollama_url)}</code>.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return False
    if not model_available:
        st.markdown(
            f"""
            <div class='compliance-card' style='border-color: rgba(245, 158, 11, 0.4);'>
                <strong style='color:#f59e0b;'>⚠️ Model Not Installed</strong>
                <p style='color:var(--text-secondary); font-size:14px; margin-top:5px;'>Configured model <code>{html.escape(selected_llm)}</code> is not available in Ollama.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return False
    if embed_err is not None:
        st.markdown(
            f"""
            <div class='compliance-card' style='border-color: rgba(239, 68, 68, 0.4);'>
                <strong style='color:#ef4444;'>🚨 Embedding Model Error</strong>
                <p style='color:var(--text-secondary); font-size:14px; margin-top:5px;'>{html.escape(str(embed_err))}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return False
    return True


def render_unified_export_bar(
    scope: str,
    key_prefix: str,
    audit_id: Optional[int] = None,
    audit_ids: Optional[List[int]] = None,
    records: Optional[List[Dict[str, Any]]] = None,
    report_title: Optional[str] = None,
):
    """Render synchronized PDF, CSV, and JSON download buttons for single, batch, or historical views."""
    stable_tag = (
        str(audit_id)
        if audit_id is not None
        else ("_".join(map(str, audit_ids[:3])) if audit_ids else datetime.now().strftime("%Y%m%d"))
    )
    c_pdf, c_csv, c_json = st.columns(3)

    with c_pdf:
        pdf_eligible = True
        ineligible_msg = ""
        pdf_label = "📥 Export PDF"
        if scope == "single" and audit_id is not None:
            rec = audit_db.get_audit_by_id(audit_id)
            pdf_eligible, ineligible_msg = audit_db.is_certificate_eligible(rec)
            if rec and rec.get("status") == "COMPLIANT":
                pdf_label = "📄 Download Certificate (PDF)"
            elif rec and rec.get("status") == "NON_COMPLIANT":
                pdf_label = "📄 Download Discrepancy Report (PDF)"

        if not pdf_eligible:
            st.button(
                "🚫 Certificate Disabled (Incomplete Audit)",
                disabled=True,
                key=f"{key_prefix}_pdf_disabled",
                help=ineligible_msg,
                use_container_width=True,
            )
        else:
            try:
                pdf_bytes = audit_db.generate_report(
                    export_format="pdf",
                    scope=scope,
                    audit_id=audit_id,
                    audit_ids=audit_ids,
                    records=records,
                    report_title=report_title,
                )
                st.download_button(
                    label=pdf_label,
                    data=pdf_bytes,
                    file_name=f"compliance_{scope}_{stable_tag}.pdf",
                    mime="application/pdf",
                    key=f"{key_prefix}_pdf",
                    use_container_width=True,
                )
            except Exception as err:
                st.error(f"PDF generation error: {err}")

    with c_csv:
        try:
            csv_text = audit_db.generate_report(
                export_format="csv",
                scope=scope,
                audit_id=audit_id,
                audit_ids=audit_ids,
                records=records,
            )
            st.download_button(
                label="📥 Export CSV",
                data=csv_text,
                file_name=f"compliance_{scope}_{stable_tag}.csv",
                mime="text/csv",
                key=f"{key_prefix}_csv",
                use_container_width=True,
            )
        except Exception as err:
            st.error(f"CSV generation error: {err}")

    with c_json:
        try:
            json_text = audit_db.generate_report(
                export_format="json",
                scope=scope,
                audit_id=audit_id,
                audit_ids=audit_ids,
                records=records,
            )
            st.download_button(
                label="📥 Export JSON",
                data=json_text,
                file_name=f"compliance_{scope}_{stable_tag}.json",
                mime="application/json",
                key=f"{key_prefix}_json",
                use_container_width=True,
            )
        except Exception as err:
            st.error(f"JSON generation error: {err}")


def render_compliance_report(
    structured_res: dict,
    verified_findings: list[dict],
    selected_llm: str,
    selected_embed: str,
    active_embed_dim: int | None,
    evidence_summary: Optional[dict] = None,
    audit_id: Optional[int] = None,
):
    """Render unified Evidence-Based Compliance Report with citation & attribution badges."""
    status = structured_res.get("status", "INSUFFICIENT_EVIDENCE")
    ev_summary = evidence_summary or summarize_evidence_quality(verified_findings)

    with st.container(border=True):
        st.subheader("Audit Verdict")
        if status == "NON_COMPLIANT":
            st.error("⚠️ Audit Verdict: NON-COMPLIANT")
        elif status == "COMPLIANT":
            st.success("✅ Audit Verdict: COMPLIANT")
        else:
            st.warning("⚠️ Audit Verdict: INSUFFICIENT EVIDENCE")

        if ev_summary.get("total_findings", 0) > 0:
            st.caption(
                f"🛡️ Evidence Verification Confidence: **{ev_summary['evidence_confidence_pct']}%** "
                f"({ev_summary['verified_count']} verbatim verified, "
                f"{ev_summary['partial_count']} partial, "
                f"{ev_summary['unverified_count']} unverified)"
                + (f" • Saved as Audit #{audit_id}" if audit_id else "")
            )

        st.divider()
        st.markdown("#### Executive Summary")
        st.write(structured_res.get("reason", "N/A"))
        st.divider()

        st.markdown("#### Evidence-Verified Findings & Citations")
        if not verified_findings:
            st.info(structured_res.get("reason", "No specific policy discrepancy findings identified."))
        else:
            for idx, finding in enumerate(verified_findings):
                with st.container(border=True):
                    prov = finding.get("regulatory_provision", "Regulatory Requirement")
                    src_doc = finding.get("source_document", "Internal Policy Context")
                    attr_note = ""
                    if finding.get("attribution_status") == "corrected":
                        attr_note = " *(source auto-corrected from evidence chunk)*"
                    elif finding.get("attribution_status") == "auto_resolved":
                        attr_note = " *(source resolved from chunk)*"
                    st.markdown(f"**Finding #{idx+1}: {prov}** `({src_doc})`{attr_note}")

                    is_verified = finding.get("is_verified", True)
                    ver_note = finding.get("verification_note", "")
                    if is_verified:
                        st.caption(f"✓ Evidence Status: {ver_note}")
                    else:
                        st.warning(f"⚠️ Evidence Status: {ver_note}")

                    quote = finding.get("exact_quotation") or finding.get("conflicting_text") or "None"
                    st.markdown("**Flagged Policy Text:**")
                    if str(quote).strip().lower() not in ("none", "n/a", ""):
                        st.info(f'"{quote}"')
                    else:
                        st.caption("No specific conflicting text cited.")

                    st.markdown("**Discrepancy Analysis:**")
                    st.write(finding.get("discrepancy") or finding.get("reason") or "N/A")

                    st.markdown("**Remediation:**")
                    st.write(finding.get("recommended_action") or "None")

                    if finding.get("confidence_assessment"):
                        st.caption(f"Assessment: {finding.get('confidence_assessment')}")

        st.divider()
        st.markdown("#### Overall Remediation Prescription")
        st.info(structured_res.get("recommended_action", "None"))
        st.divider()

        dim_str = f"{active_embed_dim}-dim" if active_embed_dim else "N/A"
        st.caption(f"ENGINE: {selected_llm} | EMBEDDING: {selected_embed} ({dim_str})")
        st.caption(f"⚖️ Legal Notice: {structured_res.get('limitations', 'Automated compliance screening; requires legal counsel review.')}")


def render_retrieved_evidence_and_timings(
    retrieved_nodes: List[Any],
    retrieval_stats: Dict[str, Any],
    timings: Dict[str, Any],
    selected_llm: str,
    key_suffix: str = "single",
):
    """Display transparent hybrid retrieval evidence chunks and execution timings."""
    if retrieved_nodes:
        docs_count = len(retrieval_stats.get("unique_documents_scanned", []))
        with st.expander(f"📚 View Retrieved Policy Evidence ({len(retrieved_nodes)} chunks across {docs_count} policy docs)", expanded=False):
            st.caption(
                f"Hybrid Full-Corpus Ranking (75% Semantic Cosine + 25% Regulatory Term Overlap) • "
                f"Coverage: {retrieval_stats.get('corpus_coverage_pct', 100.0)}%"
            )
            for i, node in enumerate(retrieved_nodes):
                sem = getattr(node, "score", None)
                meta = getattr(getattr(node, "node", node), "metadata", {}) or {}
                hyb = meta.get("_hybrid_score", getattr(node, "hybrid_score", None))
                matched = meta.get("_matched_terms", getattr(node, "matched_terms", []))
                doc_name = meta.get("file_name", f"Chunk {i + 1}")
                score_parts = []
                if hyb is not None:
                    score_parts.append(f"Hybrid: {hyb:.4f}")
                if sem is not None:
                    score_parts.append(f"Semantic: {sem:.4f}")
                if matched:
                    score_parts.append(f"Matched: {', '.join(matched[:4])}")
                score_str = f" ({' | '.join(score_parts)})" if score_parts else ""
                st.markdown(f"**Document: {html.escape(doc_name)}**{html.escape(score_str)}:")
                st.text(node.get_content())

    with st.expander("⏱️ Analysis Performance Breakdown", expanded=False):
        st.caption(
            f"Retrieval + hybrid ranking: {timings.get('retrieval_s', 0)}s | "
            f"Local LLM reasoning: {timings.get('llm_s', 0)}s | "
            f"Citation verification: {timings.get('verify_s', 0)}s | "
            f"Total: {timings.get('total_s', 0)}s"
        )
        st.caption(
            f"Model: {selected_llm} | keep_alive: {OLLAMA_KEEP_ALIVE} | "
            f"max_tokens: {OLLAMA_MAX_TOKENS} | scope: All Indexed Chunks ({len(retrieved_nodes)} ranked)"
        )


# --- Consolidated Tab Views ---

def render_unified_audit_tab(
    selected_embed: str,
    selected_llm: str,
    ollama_url: str,
    active_embed_dim: Optional[int],
    indexed_points: int,
    can_run: bool,
):
    """Tab 1: Unified Compliance Audit Engine (Single Text, Multi-Clause, Single/Multi-PDF & Preset Suites)."""
    st.markdown("<h3 class='theme-heading-h3'>⚖️ Unified Regulatory Source Input</h3>", unsafe_allow_html=True)
    st.markdown(
        "<p class='theme-subtext'>Audit a single statute, multi-clause text (<code>---</code>), 1 or multiple PDF/TXT files, or curated preset suites using one unified engine.</p>",
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns([1.05, 1.0], gap="large")
    prepared_items: List[Dict[str, str]] = []
    source_summary_label = "Compliance Audit"

    with col_left:
        input_source = st.radio(
            "Regulatory Source Mode",
            options=[
                "✍️ Direct Text / Multi-Clause",
                "📄 Upload Document(s) (PDF / TXT / MD)",
                "📚 Curated Regulatory Suites",
            ],
            horizontal=True,
            key="unified_input_source_radio",
        )

        if input_source == "✍️ Direct Text / Multi-Clause":
            raw_text = st.text_area(
                "Regulatory Text (separate multiple clauses with '---' for automatic batch evaluation)",
                value=DEFAULT_MOCK_REGULATION,
                height=340,
                key="unified_raw_text",
            )
            prepared_items = prepare_regulatory_items("text", raw_text=raw_text)
            if len(prepared_items) > 1:
                st.caption(f"⚡ Detected **{len(prepared_items)} clauses** separated by `---` (will run as unified batch).")
                source_summary_label = f"Multi-Clause Direct Text ({len(prepared_items)} clauses)"
            elif len(prepared_items) == 1:
                source_summary_label = prepared_items[0]["title"]

        elif input_source == "📄 Upload Document(s) (PDF / TXT / MD)":
            uploaded_reg_files = st.file_uploader(
                "Upload 1, 2, or more Regulatory Documents",
                type=["pdf", "txt", "md"],
                accept_multiple_files=True,
                key="unified_reg_file_uploader",
                help="Upload single or multiple distinct PDFs/TXT files to evaluate against your indexed policies.",
            )
            if not uploaded_reg_files:
                st.info("👆 Upload one or more regulatory PDF, TXT, or MD documents above.")
            else:
                strategy = "individual"
                if len(uploaded_reg_files) > 1:
                    st.success(f"✓ Ready with **{len(uploaded_reg_files)}** uploaded documents.")
                    strategy_choice = st.radio(
                        "Multi-Document Strategy",
                        options=[
                            "Audit Each Document Separately (Recommended Batch)",
                            "Merge & Audit All Documents in One Pass",
                        ],
                        key="unified_multi_pdf_strategy",
                    )
                    strategy = "merge" if strategy_choice.startswith("Merge") else "individual"

                prepared_items = prepare_regulatory_items(
                    "files",
                    uploaded_files=uploaded_reg_files,
                    multi_file_strategy=strategy,
                )
                if len(prepared_items) == 1:
                    edited_text = st.text_area(
                        f"Extracted Content ({prepared_items[0]['source_name']}) — Editable",
                        value=prepared_items[0]["text"],
                        height=250,
                        key="unified_file_preview_edit",
                    )
                    prepared_items[0]["text"] = edited_text
                    source_summary_label = prepared_items[0]["title"]
                else:
                    source_summary_label = f"Multi-Document Audit ({len(prepared_items)} files)"
                    with st.expander(f"👁️ Preview Extracted Texts ({len(prepared_items)} files)", expanded=False):
                        for idx, item in enumerate(prepared_items):
                            st.markdown(f"**{item['source_name']}**")
                            st.text_area(item["source_name"], value=item["text"][:1000], height=90, disabled=True, key=f"reg_prev_{idx}_{item['source_name']}")
        else:
            suite_choice = st.selectbox(
                "Select Curated Regulatory Suite",
                options=list(BATCH_REGULATION_SUITES.keys()),
                key="unified_suite_choice",
            )
            prepared_items = prepare_regulatory_items("suite", suite_name=suite_choice)
            preview_text = "\n\n---\n\n".join(f"### {it['source_name']}\n{it['text']}" for it in prepared_items)
            st.caption(f"Loaded **{len(prepared_items)}** clauses in `{suite_choice}`:")
            st.text_area("Suite Clauses Preview", value=preview_text, height=250, disabled=True, key="unified_suite_preview")
            source_summary_label = suite_choice

    with col_right:
        st.markdown("<h3 class='theme-heading-h3'>🔍 Audit Orchestration & Output</h3>", unsafe_allow_html=True)
        st.markdown("<p class='theme-subtext'>Full-corpus hybrid retrieval + deterministic local verification:</p>", unsafe_allow_html=True)

        action_label = (
            f"⚡ Run Unified Batch Audit ({len(prepared_items)} items)"
            if len(prepared_items) > 1
            else "Run Compliance Analysis"
        )
        run_btn = st.button(action_label, type="primary" if can_run else "secondary", disabled=not can_run, key="btn_unified_run")
        st.markdown("<hr class='theme-divider'>", unsafe_allow_html=True)

        if run_btn:
            if not prepared_items:
                st.error("Please enter regulatory text or upload at least one readable document.")
                return

            try:
                index = get_compliance_index(selected_embed, COLLECTION_NAME)
                llm = get_ollama_llm(selected_llm, ollama_url)

                if len(prepared_items) == 1:
                    with st.spinner(f"Running hybrid policy retrieval & analysis ({selected_llm})..."):
                        res = ComplianceAuditEngine.run_single_audit(
                            regulation_text=prepared_items[0]["text"],
                            regulation_title=prepared_items[0]["title"],
                            index=index,
                            llm=llm,
                            total_indexed_points=indexed_points,
                            selected_llm=selected_llm,
                            selected_embed=selected_embed,
                            active_embed_dim=active_embed_dim,
                            save_to_db=True,
                        )
                    st.session_state["last_audit_view"] = {
                        "mode": "single",
                        "res": res,
                        "selected_llm": selected_llm,
                        "selected_embed": selected_embed,
                        "active_embed_dim": active_embed_dim,
                    }
                    st.toast(f"Audit recorded in history (#{res['audit_id']})", icon="💾")
                else:
                    progress_bar = st.progress(0.0, text="Initializing unified batch audit...")

                    def _on_progress(step: int, total: int, title: str):
                        progress_bar.progress(step / total, text=f"Evaluating ({step}/{total}): {title}...")

                    batch_out = ComplianceAuditEngine.run_batch_audit(
                        items=prepared_items,
                        index=index,
                        llm=llm,
                        total_indexed_points=indexed_points,
                        selected_llm=selected_llm,
                        selected_embed=selected_embed,
                        active_embed_dim=active_embed_dim,
                        progress_callback=_on_progress,
                        save_to_db=True,
                    )
                    progress_bar.progress(1.0, text="✓ Unified batch audit completed!")
                    st.session_state["last_audit_view"] = {
                        "mode": "batch",
                        "batch_out": batch_out,
                        "source_summary_label": source_summary_label,
                    }
            except Exception as err:
                st.error(f"Compliance engine error: {err}")

        # Render persisted audit output across Streamlit download reruns
        persisted = st.session_state.get("last_audit_view")
        if persisted:
            if persisted["mode"] == "single":
                res = persisted["res"]
                if "raw_output" in res["structured_res"]:
                    st.warning("AI output required recovery parsing. Review raw summary carefully.")
                render_compliance_report(
                    structured_res=res["structured_res"],
                    verified_findings=res["verified_findings"],
                    selected_llm=persisted["selected_llm"],
                    selected_embed=persisted["selected_embed"],
                    active_embed_dim=persisted["active_embed_dim"],
                    evidence_summary=res["evidence_summary"],
                    audit_id=res["audit_id"],
                )
                render_retrieved_evidence_and_timings(
                    retrieved_nodes=res["retrieved_nodes"],
                    retrieval_stats=res["retrieval_stats"],
                    timings=res["timings"],
                    selected_llm=persisted["selected_llm"],
                    key_suffix="single",
                )
                if res.get("audit_id"):
                    st.markdown("#### 📤 Export Audit Certificate & Reports")
                    render_unified_export_bar(
                        scope="single",
                        audit_id=res["audit_id"],
                        key_prefix=f"single_exp_{res['audit_id']}",
                    )
            elif persisted["mode"] == "batch":
                batch_out = persisted["batch_out"]
                lbl = persisted["source_summary_label"]
                score = batch_out["batch_score_pct"]
                score_color = "#10b981" if score >= 80 else ("#f59e0b" if score >= 50 else "#ef4444")
                with st.container(border=True):
                    st.markdown(f"### 📋 Batch Compliance Summary &bull; `{html.escape(lbl)}`")
                    st.markdown(
                        f"**Evaluated:** {batch_out['total_count']} &nbsp;|&nbsp; "
                        f"✅ Compliant: **{batch_out['compliant_count']}** &nbsp;|&nbsp; "
                        f"🚨 Violations: **{batch_out['non_compliant_count']}** &nbsp;|&nbsp; "
                        f"🛡️ Citation Confidence: **{batch_out['evidence_summary']['evidence_confidence_pct']}%** &nbsp;|&nbsp; "
                        f"⏱️ **{batch_out['total_latency_s']}s**"
                    )
                    st.markdown(f"<h2 style='color:{score_color}; margin: 6px 0;'>Batch Compliance Score: {score}%</h2>", unsafe_allow_html=True)

                    st.markdown("**Export Exact Batch Report:**")
                    render_unified_export_bar(
                        scope="batch",
                        audit_ids=batch_out["audit_ids"],
                        report_title=f"Batch Compliance Report - {lbl}",
                        key_prefix=f"batch_exp_{'_'.join(map(str, batch_out['audit_ids']))}",
                    )

                st.markdown("#### Item-by-Item Verified Results")
                for item_res in batch_out["results"]:
                    st_val = item_res["status"]
                    badge_col = "#10b981" if st_val == "COMPLIANT" else ("#ef4444" if st_val == "NON_COMPLIANT" else "#f59e0b")
                    lat = item_res["timings"]["total_s"]
                    with st.expander(f"{item_res['regulation_title']} — {st_val} ({lat}s)", expanded=(st_val == "NON_COMPLIANT")):
                        st.markdown(
                            f"**Verdict:** <span style='color:{badge_col}; font-weight:700;'>{st_val}</span> (Audit #{item_res['audit_id']}) &nbsp;|&nbsp; "
                            f"**Evidence Confidence:** {item_res['evidence_summary']['evidence_confidence_pct']}%",
                            unsafe_allow_html=True,
                        )
                        st.write(item_res["structured_res"].get("reason", ""))
                        if item_res["structured_res"].get("recommended_action"):
                            st.markdown(f"**Remediation:** `{item_res['structured_res']['recommended_action']}`")
                        for f in item_res["verified_findings"]:
                            icon = "✓" if f.get("is_verified", True) else "⚠️"
                            st.caption(f"{icon} [{f.get('source_document')}] {f.get('discrepancy')}")


def render_intelligence_dashboard_tab():
    """Tab 2: Consolidated Compliance Intelligence Dashboard (Health Score + Risk Matrix + Audit Ledger + Unified Exports)."""
    st.markdown("<h2 class='theme-heading-h2'>📊 Compliance Intelligence Dashboard</h2>", unsafe_allow_html=True)
    st.markdown("<p class='theme-subtext'>Unified executive posture score, high-risk internal policy matrix, audit trajectory, and searchable ledger.</p>", unsafe_allow_html=True)

    stats = audit_db.calculate_health_score()
    score_pct = stats["health_score_pct"]
    rating_color = stats["rating_color"]
    rating_label = stats["rating_label"]

    # 1. Health Score Hero Banner
    with st.container(border=True):
        sc_col1, sc_col2 = st.columns([1.4, 2.6])
        with sc_col1:
            st.markdown(
                f"""
                <div style='text-align: center; padding: 18px;'>
                    <div style='font-size: 56px; font-weight: 800; color: {rating_color}; line-height: 1;'>{score_pct}%</div>
                    <div style='font-size: 13px; font-weight: 700; color: {rating_color}; letter-spacing: 0.08em; margin-top: 8px;'>{rating_label}</div>
                    <p style='color: var(--text-muted); font-size: 12px; margin-top: 8px;'>Based on {stats['total_audits']} persisted audits</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with sc_col2:
            if score_pct >= 90:
                st.success("🟢 **Strong Compliance Posture**: Internal policies align closely with statutory mandates.")
            elif score_pct >= 75:
                st.info("🔵 **Acceptable Alignment**: Majority of rules conform; targeted updates recommended.")
            elif score_pct >= 50:
                st.warning("🟡 **Elevated Drift Warning**: Multiple policy guidelines conflict with active regulations.")
            else:
                st.error("🔴 **Critical Legal Exposure**: Severe compliance vulnerabilities require immediate policy revision.")

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Audits", stats["total_audits"])
            k2.metric("Compliant", stats["compliant_count"])
            k3.metric("Violations", stats["non_compliant_count"])
            k4.metric("Inconclusive", stats["insufficient_count"])
            k5.metric("Citation Trust", f"{stats.get('evidence_verification_rate_pct', 100.0)}%")

    # 2. Risk Matrix & Trend Trajectory
    r_col1, r_col2 = st.columns([1, 1], gap="large")
    with r_col1:
        st.markdown("<h3 class='theme-heading-h3'>🚨 High-Risk Policy Vulnerability Matrix</h3>", unsafe_allow_html=True)
        high_risk = stats.get("high_risk_policies", [])
        if not high_risk:
            st.success("✓ No internal policy files currently flagged with compliance conflicts.")
        else:
            for item in high_risk:
                with st.container(border=True):
                    st.markdown(f"**📄 `{item['policy']}`**")
                    st.markdown(
                        f"<span style='color:#ef4444; font-weight:700;'>{item['conflicts']} Conflict(s) ({item.get('risk_share_pct', 0)}% share)</span>",
                        unsafe_allow_html=True,
                    )
                    st.caption("Priority: Amend policy clauses to eliminate statutory drift.")

    with r_col2:
        st.markdown("<h3 class='theme-heading-h3'>📈 Audit Trajectory Stream</h3>", unsafe_allow_html=True)
        trend = stats.get("recent_trend", [])
        if not trend:
            st.info("Run an audit to establish compliance trajectory.")
        else:
            trend_badges = []
            for st_item in trend:
                if st_item == "COMPLIANT":
                    trend_badges.append("<span style='background:rgba(16,185,129,0.2); color:#10b981; padding:4px 8px; border-radius:6px; font-size:11px; font-weight:700; margin:2px;'>PASS</span>")
                elif st_item == "NON_COMPLIANT":
                    trend_badges.append("<span style='background:rgba(239,68,68,0.2); color:#ef4444; padding:4px 8px; border-radius:6px; font-size:11px; font-weight:700; margin:2px;'>FAIL</span>")
                else:
                    trend_badges.append("<span style='background:rgba(245,158,11,0.2); color:#f59e0b; padding:4px 8px; border-radius:6px; font-size:11px; font-weight:700; margin:2px;'>INSUFF</span>")

            st.markdown(f"<div style='display:flex; flex-wrap:wrap; gap:6px; margin-bottom:15px;'>{' '.join(trend_badges)}</div>", unsafe_allow_html=True)
            pass_rate = round((stats["compliant_count"] / max(stats["total_audits"], 1)) * 100, 1)
            st.progress(pass_rate / 100.0, text=f"Cumulative Pass Rate: {pass_rate}%")

    st.markdown("<hr class='theme-divider'>", unsafe_allow_html=True)

    # 3. Searchable Audit History Ledger & Unified Filtered Exports
    st.markdown("<h3 class='theme-heading-h3'>📜 Audit History Ledger &amp; Unified Exports</h3>", unsafe_allow_html=True)
    f_col1, f_col2 = st.columns([1.2, 2.2])
    with f_col1:
        status_choice = st.selectbox(
            "Filter Verdict",
            options=["ALL", "NON_COMPLIANT", "COMPLIANT", "INSUFFICIENT_EVIDENCE"],
            key="hist_filter_status",
        )
    with f_col2:
        search_query = st.text_input(
            "Search Audits",
            placeholder="Search regulation titles, summaries, remediation...",
            key="hist_search_query",
        )

    records = audit_db.get_audit_records(status_filter=status_choice, search_query=search_query, limit=100)

    if records:
        st.caption(f"Export filtered view (**{len(records)}** record(s)):")
        render_unified_export_bar(
            scope="history",
            records=records,
            report_title=f"Filtered Audit Report (Status: {status_choice})",
            key_prefix="hist_exp",
        )
        st.write("")
    else:
        st.info("No audit records found matching the current filter criteria.")
        return

    for rec in records:
        status = rec.get("status", "INSUFFICIENT_EVIDENCE")
        badge_class = "badge-compliant" if status == "COMPLIANT" else ("badge-non-compliant" if status == "NON_COMPLIANT" else "badge-insufficient")
        badge_symbol = "✅ COMPLIANT" if status == "COMPLIANT" else ("🚨 NON-COMPLIANT" if status == "NON_COMPLIANT" else "⚠️ INSUFFICIENT EVIDENCE")

        with st.container(border=True):
            hdr_left, hdr_right = st.columns([3, 1])
            with hdr_left:
                st.markdown(
                    f"**Audit #{rec['id']}** &nbsp;|&nbsp; 🕒 `{rec['timestamp']}` &nbsp;|&nbsp; <span class='{badge_class}'>{badge_symbol}</span>",
                    unsafe_allow_html=True,
                )
                st.markdown(f"#### {html.escape(rec.get('regulation_title') or 'Regulatory Check')}")
            with hdr_right:
                st.caption(f"🤖 `{rec.get('model_used', 'N/A')}`")
                st.caption(f"⚡ `{rec.get('execution_time_seconds', 0.0)}s`")

            st.markdown(f"**Executive Summary:** {html.escape(rec.get('reason', 'N/A'))}")
            if rec.get("recommended_action"):
                st.markdown(f"**Action Required:** `{rec.get('recommended_action')}`")

            with st.expander("🔍 View Evaluated Regulation & Verified Citations", expanded=False):
                st.text(rec.get("regulation_text", ""))
                for idx, f in enumerate(rec.get("findings", [])):
                    prov = f.get("regulatory_provision", "Provision")
                    src = f.get("source_document", "Context")
                    ver_tag = "✓" if f.get("is_verified", True) else "⚠️ UNVERIFIED"
                    st.markdown(f"- **Finding #{idx+1} ({prov})** `[{src}]` {ver_tag}")
                    if f.get("exact_quotation") and f.get("exact_quotation") != "None":
                        st.caption(f'Policy Quote: "{f.get("exact_quotation")}"')
                    st.write(f"Explanation: {f.get('discrepancy', 'N/A')}")

                sources = rec.get("policy_sources", [])
                if sources:
                    st.markdown(f"**Policy Documents Referenced:** {', '.join(f'`{s}`' for s in sources)}")

            c_pdf, c_del = st.columns([2.5, 1])
            with c_pdf:
                eligible, inelig_msg = audit_db.is_certificate_eligible(rec)
                if not eligible:
                    st.button(
                        "🚫 Certificate Unavailable (Incomplete / Failed Audit)",
                        disabled=True,
                        key=f"dl_pdf_disabled_{rec['id']}",
                        help=inelig_msg,
                        use_container_width=True,
                    )
                else:
                    btn_lbl = "📄 Download PDF Certificate" if status == "COMPLIANT" else "📄 Download Discrepancy Report (PDF)"
                    try:
                        single_pdf = audit_db.generate_report(export_format="pdf", scope="single", audit_id=rec["id"])
                        st.download_button(
                            label=btn_lbl,
                            data=single_pdf,
                            file_name=f"compliance_certificate_audit_{rec['id']}.pdf",
                            mime="application/pdf",
                            key=f"dl_pdf_single_{rec['id']}",
                            use_container_width=True,
                        )
                    except Exception as err:
                        st.error(f"PDF generation failed for Audit #{rec['id']}: {err}")
            with c_del:
                if st.button("🗑️ Delete", key=f"del_rec_{rec['id']}", use_container_width=True):
                    audit_db.delete_audit_record(rec["id"])
                    st.toast(f"Deleted audit record #{rec['id']}", icon="🗑️")
                    st.rerun()

    st.markdown("<hr class='theme-divider'>", unsafe_allow_html=True)
    with st.expander("⚠️ Database Maintenance (Purge History)", expanded=False):
        st.warning("This permanently deletes all saved audit records from `audit_history.db`.")
        confirm_purge = st.checkbox("I confirm I want to wipe all audit records.", key="confirm_purge_audits")
        if st.button("Clear All History", type="secondary", disabled=not confirm_purge):
            count = audit_db.clear_all_audits()
            st.success(f"Cleared {count} audit records.")
            st.rerun()


def render_drift_monitor_tab(
    selected_embed: str,
    selected_llm: str,
    ollama_url: str,
    active_embed_dim: Optional[int],
    indexed_points: int,
    can_run: bool,
):
    """Tab 3: Regulatory Change & Policy Drift Analysis (Benchmarks + Full-Corpus Drift Sweep)."""
    st.markdown("<h2 class='theme-heading-h2'>🚨 Regulatory Change &amp; Policy Drift Analysis</h2>", unsafe_allow_html=True)
    st.markdown(
        "<p class='theme-subtext'>Screen emerging statutory revisions individually or scan all regulatory benchmarks at once to detect policy drift early.</p>",
        unsafe_allow_html=True,
    )

    full_scan_option = "🔍 Scan All Regulatory Benchmarks (Full Drift Sweep)"
    custom_option = "✍️ Custom Statutory Update..."
    preset_choice = st.selectbox(
        "Select Regulatory Benchmark or Drift Scan Scope",
        options=[full_scan_option] + list(DRIFT_PRESETS.keys()) + [custom_option],
        key="drift_preset_choice",
    )

    if preset_choice == full_scan_option:
        st.info(
            f"Evaluates all **{len(DRIFT_PRESETS)}** emerging regulatory benchmarks "
            f"({', '.join(p['category'] for p in DRIFT_PRESETS.values())}) against 100% of indexed policies."
        )
        if st.button("⚡ Run Full Regulatory Drift Sweep", type="primary" if can_run else "secondary", disabled=not can_run, key="btn_run_full_drift"):
            try:
                index = get_compliance_index(selected_embed, COLLECTION_NAME)
                llm = get_ollama_llm(selected_llm, ollama_url)
                sweep_items = [
                    {"title": f"Drift Scan: {info['title']}", "text": info["text"]}
                    for info in DRIFT_PRESETS.values()
                ]
                progress = st.progress(0.0, text="Scanning regulatory drift benchmarks...")
                sweep_res = ComplianceAuditEngine.run_batch_audit(
                    items=sweep_items,
                    index=index,
                    llm=llm,
                    total_indexed_points=indexed_points,
                    selected_llm=selected_llm,
                    selected_embed=selected_embed,
                    active_embed_dim=active_embed_dim,
                    progress_callback=lambda s, t, title: progress.progress(s / t, text=f"Screening ({s}/{t}): {title}..."),
                    save_to_db=True,
                )
                progress.progress(1.0, text="✓ Full drift sweep complete!")
                st.session_state["last_drift_sweep_view"] = {
                    "sweep_res": sweep_res,
                    "selected_llm": selected_llm,
                    "selected_embed": selected_embed,
                    "active_embed_dim": active_embed_dim,
                }
            except Exception as err:
                st.error(f"Drift sweep failed: {err}")

        persisted_sweep = st.session_state.get("last_drift_sweep_view")
        if persisted_sweep:
            sweep_res = persisted_sweep["sweep_res"]
            drifts = sweep_res["non_compliant_count"]
            if drifts > 0:
                st.error(f"🚨 **CRITICAL POLICY DRIFT**: {drifts} of {sweep_res['total_count']} benchmarks conflict with internal policies.")
            else:
                st.success("🟢 **ZERO POLICY DRIFT ACROSS ALL BENCHMARKS**: Internal policies conform to all screened mandates.")

            render_unified_export_bar(
                scope="batch",
                audit_ids=sweep_res["audit_ids"],
                report_title="Regulatory Change & Policy Drift Sweep Report",
                key_prefix=f"drift_sweep_exp_{'_'.join(map(str, sweep_res['audit_ids']))}",
            )
            for r in sweep_res["results"]:
                with st.expander(f"{r['regulation_title']} — {r['status']}", expanded=(r["status"] == "NON_COMPLIANT")):
                    render_compliance_report(
                        structured_res=r["structured_res"],
                        verified_findings=r["verified_findings"],
                        selected_llm=persisted_sweep["selected_llm"],
                        selected_embed=persisted_sweep["selected_embed"],
                        active_embed_dim=persisted_sweep["active_embed_dim"],
                        evidence_summary=r["evidence_summary"],
                        audit_id=r["audit_id"],
                    )
        return

    if preset_choice in DRIFT_PRESETS:
        info = DRIFT_PRESETS[preset_choice]
        d_title = info["title"]
        sev_color = "#ef4444" if info["severity"] == "CRITICAL" else ("#f59e0b" if info["severity"] == "HIGH" else "#3b82f6")
        st.markdown(
            f"""
            <div class='compliance-card' style='padding: 16px; margin-bottom: 15px;'>
                <div style='display: flex; justify-content: space-between; align-items: center;'>
                    <strong style='font-size: 15px;'>{html.escape(d_title)}</strong>
                    <span style='background: {sev_color}22; border: 1px solid {sev_color}; color: {sev_color}; padding: 3px 10px; border-radius: 12px; font-size: 11px; font-weight: 700;'>
                        {info['severity']} • {info['effective_horizon']}
                    </span>
                </div>
                <p style='color: var(--text-muted); font-size: 13px; margin: 6px 0 0 0;'>
                    <strong>Domain:</strong> {html.escape(info['category'])} | {html.escape(info['description'])}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        default_eval_text = info["text"]
    else:
        d_title = "Custom Regulatory Change Assessment"
        default_eval_text = ""

    eval_text = st.text_area("Statutory Mandate Text", value=default_eval_text, height=190, key="drift_eval_box")

    if st.button("⚡ Run Policy Drift Evaluation", type="primary" if can_run else "secondary", disabled=not can_run, key="btn_run_drift"):
        if not eval_text.strip():
            st.error("Please enter or select a regulatory mandate.")
            return
        try:
            with st.spinner("Evaluating regulatory change impact across all indexed policies..."):
                index = get_compliance_index(selected_embed, COLLECTION_NAME)
                llm = get_ollama_llm(selected_llm, ollama_url)
                res = ComplianceAuditEngine.run_single_audit(
                    regulation_text=eval_text,
                    regulation_title=d_title,
                    index=index,
                    llm=llm,
                    total_indexed_points=indexed_points,
                    selected_llm=selected_llm,
                    selected_embed=selected_embed,
                    active_embed_dim=active_embed_dim,
                    save_to_db=True,
                )
            st.session_state["last_drift_single_view"] = {
                "res": res,
                "selected_llm": selected_llm,
                "selected_embed": selected_embed,
                "active_embed_dim": active_embed_dim,
            }
            if res.get("audit_id"):
                st.toast(f"Drift evaluation logged (#{res['audit_id']})", icon="💾")
        except Exception as err:
            st.error(f"Drift analysis failed: {err}")

    persisted_drift = st.session_state.get("last_drift_single_view")
    if persisted_drift:
        res = persisted_drift["res"]
        status = res["status"]
        if status == "NON_COMPLIANT":
            st.error("🚨 **POLICY DRIFT DETECTED**: Active conflicts identified between internal policies and this regulation.")
        elif status == "COMPLIANT":
            st.success("🟢 **ZERO POLICY DRIFT**: Internal policies already conform to this regulatory mandate.")
        else:
            st.warning("⚠️ **INSUFFICIENT POLICY EVIDENCE**: Internal policies do not sufficiently cover this mandate.")

        render_compliance_report(
            structured_res=res["structured_res"],
            verified_findings=res["verified_findings"],
            selected_llm=persisted_drift["selected_llm"],
            selected_embed=persisted_drift["selected_embed"],
            active_embed_dim=persisted_drift["active_embed_dim"],
            evidence_summary=res["evidence_summary"],
            audit_id=res["audit_id"],
        )
        render_retrieved_evidence_and_timings(
            retrieved_nodes=res["retrieved_nodes"],
            retrieval_stats=res["retrieval_stats"],
            timings=res["timings"],
            selected_llm=persisted_drift["selected_llm"],
            key_suffix="drift",
        )
        if res.get("audit_id"):
            render_unified_export_bar(
                scope="single",
                audit_id=res["audit_id"],
                key_prefix=f"drift_exp_{res['audit_id']}",
            )


# --- Main Entrypoint ---

def main():
    initialize_directories()
    sync_theme_bridge()
    render_custom_css()

    # Sidebar: Local AI Configuration & Policy Document Manager
    with st.sidebar:
        st.markdown("<h2 class='theme-heading-h2'>⚙️ Compliance System</h2>", unsafe_allow_html=True)
        st.markdown("<p class='theme-subtext'>Fully Local AI Pipeline (Ollama + Local Embeddings + Qdrant).</p>", unsafe_allow_html=True)

        st.markdown("<hr class='theme-divider'>", unsafe_allow_html=True)
        st.markdown("<h3 class='theme-heading-h3'>🤖 Model Configurations</h3>", unsafe_allow_html=True)

        ollama_url = st.text_input("Ollama Base URL", value=OLLAMA_BASE_URL, key="ollama_base_url")
        ollama_reachable, _, available_models = check_ollama_status(ollama_url, "")

        model_options = list(available_models) if available_models else [DEFAULT_LLM_MODEL, "qwen3:8b", "qwen3:1.7b"]
        model_label_map = {}
        for m in model_options:
            if "1.7b" in m.lower():
                model_label_map[m] = f"{m} (⚡ Ultra-Fast ~3s • 100% VRAM)"
            elif "8b" in m.lower():
                model_label_map[m] = f"{m} (🧠 Deep Audit ~8s • Heavy)"
            else:
                model_label_map[m] = m

        pref_default = "qwen3:1.7b" if any("1.7b" in m for m in model_options) else DEFAULT_LLM_MODEL
        def_idx = next(
            (i for i, opt in enumerate(model_options) if opt.lower() == pref_default.lower() or opt.lower().startswith(pref_default.lower())),
            0,
        )

        selected_llm = st.selectbox(
            "Primary LLM Model",
            options=model_options,
            index=def_idx,
            format_func=lambda x: model_label_map.get(x, x),
            key="llm_model_local",
        )
        selected_embed = st.text_input("Embedding Model ID", value=DEFAULT_EMBEDDING_MODEL, key="embed_model_local")

        st.markdown("<hr class='theme-divider'>", unsafe_allow_html=True)
        st.markdown("<h3 class='theme-heading-h3'>💻 Local AI Status</h3>", unsafe_allow_html=True)

        model_available = (
            any(
                selected_llm.lower() == m.lower()
                or selected_llm.lower() == m.split(":")[0].lower()
                or m.lower().startswith(selected_llm.lower())
                for m in available_models
            )
            if ollama_reachable
            else False
        )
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

        # Policy Document Ingestion & Management
        st.markdown("<hr class='theme-divider'>", unsafe_allow_html=True)
        st.markdown("<h3 class='theme-heading-h3'>📁 Policy Ingestion</h3>", unsafe_allow_html=True)
        st.caption("Upload policy documents (.pdf, .txt, .md up to 2 GB)")

        uploaded_files = st.file_uploader(
            "Load policy documents",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            label_visibility="collapsed",
        )
        processed_uploads = st.session_state.setdefault("processed_policy_uploads", set())
        if uploaded_files:
            saved_count = 0
            policies_abs = os.path.abspath(POLICIES_DIR)
            for uploaded_file in uploaded_files:
                clean_name = sanitize_filename(uploaded_file.name)
                f_size = getattr(uploaded_file, "size", 0)
                upload_sig = f"{getattr(uploaded_file, 'file_id', clean_name)}:{f_size}"
                if upload_sig in processed_uploads:
                    continue
                if f_size == 0:
                    st.warning(f"Skipped empty file: {clean_name}")
                    processed_uploads.add(upload_sig)
                    continue
                target_path = os.path.abspath(os.path.join(POLICIES_DIR, clean_name))
                if not target_path.startswith(policies_abs):
                    st.error(f"Invalid path traversal attempt: {clean_name}")
                    continue
                overwriting = os.path.exists(target_path)
                uploaded_file.seek(0)
                with open(target_path, "wb") as f:
                    while chunk := uploaded_file.read(8 * 1024 * 1024):
                        f.write(chunk)
                processed_uploads.add(upload_sig)
                saved_count += 1
                if overwriting:
                    st.info(f"Updated existing policy: `{clean_name}`")
            if saved_count > 0:
                st.toast(f"Staged {saved_count} file(s). Click Rebuild Vector Index to index.", icon="📥")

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
                preview_text = extract_text_from_file(fp)[:1500]
                st.text_area("Preview", value=preview_text, height=100, disabled=True, key=f"prev_{filename}")

                col_d_chk, col_d_btn = st.columns([1.2, 1])
                with col_d_chk:
                    confirm_del = st.checkbox("Confirm", key=f"chk_del_{filename}")
                with col_d_btn:
                    if st.button("🗑️ Delete", key=f"btn_del_{filename}", disabled=not confirm_del, use_container_width=True):
                        try:
                            os.remove(fp)
                            st.toast(f"Deleted {filename}. Rebuild index to sync vectors.", icon="🗑️")
                            get_compliance_query_engine.clear()
                            get_compliance_index.clear()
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
                with st.spinner("Chunking (512/64) & building local Qdrant vector index..."):
                    try:
                        num_chunks, indexed_names = run_ingestion(selected_embed, selected_llm, ollama_url)
                        st.success(f"Indexed {num_chunks} policy chunks across {len(indexed_names)} documents.")
                        get_compliance_query_engine.clear()
                        get_compliance_index.clear()
                        check_qdrant_status.clear()
                        st.rerun()
                    except Exception as e:
                        st.error(f"Ingestion failed: {e}")

        st.markdown(
            f"""
            <div class='metric-container'>
                <div class='metric-val'>{indexed_points}</div>
                <div class='metric-lbl'>Stored Vector Embeddings ({vector_dim or 0}-dim)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Main Workspace Header & Streamlined 3-Tab Layout
    st.markdown('<h1 class="saas-title">🛡️ AI Compliance & Policy Drift Monitor</h1>', unsafe_allow_html=True)
    st.markdown('<p class="saas-subtitle">Enterprise-grade offline compliance intelligence powered by Ollama & Qdrant.</p>', unsafe_allow_html=True)

    can_run = check_and_render_readiness(
        indexed_points=indexed_points,
        is_index_compatible=is_index_compatible,
        compat_msg=compat_msg,
        ollama_reachable=ollama_reachable,
        ollama_url=ollama_url,
        model_available=model_available,
        selected_llm=selected_llm,
        embed_err=embed_err,
    )

    tab_audit, tab_intel, tab_drift = st.tabs([
        "🔍 Compliance Audit Engine",
        "📊 Compliance Intelligence Dashboard",
        "🚨 Regulatory Change & Policy Drift",
    ])

    with tab_audit:
        render_unified_audit_tab(
            selected_embed=selected_embed,
            selected_llm=selected_llm,
            ollama_url=ollama_url,
            active_embed_dim=active_embed_dim,
            indexed_points=indexed_points,
            can_run=can_run,
        )

    with tab_intel:
        render_intelligence_dashboard_tab()

    with tab_drift:
        render_drift_monitor_tab(
            selected_embed=selected_embed,
            selected_llm=selected_llm,
            ollama_url=ollama_url,
            active_embed_dim=active_embed_dim,
            indexed_points=indexed_points,
            can_run=can_run,
        )


if __name__ == "__main__":
    main()
