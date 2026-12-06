"""AI COMPLIANCE INTELLIGENCE — Governance & Policy Monitoring Platform.

Enterprise Midnight Intelligence interface built over the consolidated, 100% offline backend:
- Sidebar 7-Workspace Navigation (Overview, Compliance Audit, Policy Library,
  Intelligence & Analytics, Regulatory Drift, Reports & Certificates, System Health)
- Zero cloud AI dependencies (Local Ollama + HuggingFace Embeddings + Local Qdrant + SQLite + ReportLab)
- Full backward compatibility for existing test suites and headless verification.
"""

import io
import os
import re
import html
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
import qdrant_client
import streamlit as st
from dotenv import dotenv_values, load_dotenv, set_key

# Load environment variables before importing core defaults
ENV_FILE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(ENV_FILE_PATH)

from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.response_synthesizers import ResponseMode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.qdrant import QdrantVectorStore

import audit_db
import compliance_core
import ui_theme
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

APP_VERSION = "v2.5 Enterprise"
UI_INTERFACE_MODE_ENV_KEY = "UI_INTERFACE_MODE"
VALID_INTERFACE_MODES = ("beginner", "advanced")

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

DRIFT_PRESETS = compliance_core.get_drift_presets()
BATCH_REGULATION_SUITES = compliance_core.get_batch_suites()

WORKSPACE_KEYS = [
    "overview",
    "audit",
    "policies",
    "analytics",
    "drift",
    "reports",
    "health",
]

BEGINNER_NAV_LABELS = {
    "overview": "◈ Home",
    "audit": "◎ Check a Document",
    "policies": "▤ My Policies",
    "analytics": "⌘ Results & Insights",
    "drift": "⇄ Policy Changes",
    "reports": "▣ Reports",
    "health": "⚙ System Status",
}

ADVANCED_NAV_LABELS = {
    "overview": "Overview",
    "audit": "Compliance Audit",
    "policies": "Policy Library",
    "analytics": "Intelligence & Analytics",
    "drift": "Regulatory Drift",
    "reports": "Reports & Certificates",
    "health": "System Health",
}

_LEGACY_ADVANCED_LABELS = {
    "overview": "◈ Overview",
    "audit": "◎ Compliance Audit",
    "policies": "▤ Policy Library",
    "analytics": "⌘ Intelligence & Analytics",
    "drift": "⇄ Regulatory Drift",
    "reports": "▣ Reports & Certificates",
    "health": "⚙ System Health",
}

NAV_OPTIONS = [ADVANCED_NAV_LABELS[k] for k in WORKSPACE_KEYS]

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
    """Verify and initialize empty workspace directories and clean audit DB schema."""
    os.makedirs(POLICIES_DIR, exist_ok=True)
    os.makedirs(QDRANT_DB_PATH, exist_ok=True)
    try:
        audit_db.init_audit_db()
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

    return PolicyRetrievalEngine.ingest_policies(
        policies_dir=POLICIES_DIR,
        qdrant_client_inst=get_qdrant_client(),
        collection_name=COLLECTION_NAME,
        embed_model=embed_model,
        embed_model_name=embedding_model_name,
        vec_dim=vec_dim or 384,
        llm_model_inst=None,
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


# --- Mode Persistence, Navigation & Cross-Mode State Helpers ---

def load_ui_mode_preference(env_path: Optional[str] = None) -> str:
    """Load persisted interface mode ('beginner' by default on first launch)."""
    target = env_path or ENV_FILE_PATH
    raw_val = ""
    if os.path.exists(target):
        try:
            vals = dotenv_values(target)
            raw_val = str(vals.get(UI_INTERFACE_MODE_ENV_KEY) or "").strip().lower()
        except Exception:
            raw_val = ""
    if raw_val not in VALID_INTERFACE_MODES:
        raw_val = str(os.getenv(UI_INTERFACE_MODE_ENV_KEY, "")).strip().lower()
    return raw_val if raw_val in VALID_INTERFACE_MODES else "beginner"


def save_ui_mode_preference(mode: str, env_path: Optional[str] = None) -> bool:
    """Persist interface mode lightly in gitignored .env without touching databases."""
    clean_mode = str(mode or "beginner").strip().lower()
    if clean_mode not in VALID_INTERFACE_MODES:
        return False
    target = env_path or ENV_FILE_PATH
    try:
        if not os.path.exists(target):
            parent = os.path.dirname(os.path.abspath(target))
            os.makedirs(parent, exist_ok=True)
            with open(target, "a", encoding="utf-8"):
                pass
        set_key(target, UI_INTERFACE_MODE_ENV_KEY, clean_mode, quote_mode="never")
        return True
    except Exception:
        return False


def _resolve_workspace_key(target: str) -> Optional[str]:
    """Resolve canonical workspace key from either a key, Beginner label, or Advanced label."""
    if not target:
        return None
    if target in WORKSPACE_KEYS:
        return target
    for key, lbl in ADVANCED_NAV_LABELS.items():
        if target == lbl:
            return key
    for key, lbl in _LEGACY_ADVANCED_LABELS.items():
        if target == lbl:
            return key
    for key, lbl in BEGINNER_NAV_LABELS.items():
        if target == lbl:
            return key
    return None


def _navigate_to(target: str):
    """Callback-safe navigation switcher preserved across Beginner & Advanced modes."""
    ws_key = _resolve_workspace_key(target)
    if ws_key:
        st.session_state["active_workspace"] = ws_key
        st.session_state["sidebar_nav_radio"] = ws_key


class _StagedUploadedFile(io.BytesIO):
    """In-memory file-like wrapper preserving uploaded regulatory files across mode switches."""

    def __init__(self, data: bytes, name: str, size: Optional[int] = None):
        super().__init__(data)
        self.name = name
        self.size = size if size is not None else len(data)
        self._raw_data = data

    def getvalue(self) -> bytes:
        return self._raw_data


def _sync_and_resolve_staged_files(new_uploads: Optional[List[Any]]) -> List[Any]:
    """Retain uploaded regulatory documents safely when toggling Beginner <-> Advanced modes."""
    if new_uploads:
        staged_entries = []
        sig_list = []
        for uf in new_uploads:
            name = getattr(uf, "name", "uploaded_document")
            size = int(getattr(uf, "size", 0) or 0)
            sig_list.append(f"{name}:{size}")
            if isinstance(uf, _StagedUploadedFile):
                staged_entries.append({"name": name, "size": size, "data": uf.getvalue(), "ref": uf})
            elif size <= 50 * 1024 * 1024:
                try:
                    uf.seek(0)
                    raw_bytes = uf.read()
                    uf.seek(0)
                    staged_entries.append({"name": name, "size": size or len(raw_bytes), "data": raw_bytes, "ref": uf})
                except Exception:
                    staged_entries.append({"name": name, "size": size, "data": None, "ref": uf})
            else:
                staged_entries.append({"name": name, "size": size, "data": None, "ref": uf})
        st.session_state["staged_reg_files"] = staged_entries
        st.session_state["staged_reg_files_sig"] = tuple(sig_list)
        return list(new_uploads)

    cached = st.session_state.get("staged_reg_files") or []
    resolved = []
    for entry in cached:
        if entry.get("data") is not None:
            resolved.append(_StagedUploadedFile(entry["data"], entry["name"], entry["size"]))
        elif entry.get("ref") is not None:
            resolved.append(entry["ref"])
    return resolved


def init_interface_state():
    """Initialize non-widget persistent state keys without overwriting active user selections."""
    if "interface_mode" not in st.session_state or st.session_state["interface_mode"] not in VALID_INTERFACE_MODES:
        st.session_state["interface_mode"] = load_ui_mode_preference()
    if "active_workspace" not in st.session_state or st.session_state["active_workspace"] not in WORKSPACE_KEYS:
        st.session_state["active_workspace"] = "overview"

    # Persistent engine configuration defaults (never lost when sidebar expander unmounts in Beginner Mode)
    st.session_state.setdefault("cfg_ollama_url", OLLAMA_BASE_URL)
    st.session_state.setdefault("cfg_llm_model", DEFAULT_LLM_MODEL)
    st.session_state.setdefault("cfg_embed_model", DEFAULT_EMBEDDING_MODEL)

    # Persistent audit workflow inputs across mode transitions (starts cleanly at Document Upload)
    st.session_state.setdefault("staged_input_mode", "files")
    st.session_state.setdefault("staged_raw_text", "")
    st.session_state.setdefault("staged_multi_strategy", "individual")
    suite_keys = list(BATCH_REGULATION_SUITES.keys())
    st.session_state.setdefault("staged_suite_choice", suite_keys[0] if suite_keys else "")
    st.session_state.setdefault("staged_reg_files", [])
    st.session_state.setdefault("staged_reg_files_sig", ())


def _execute_compliance_audit(
    prepared_items: List[Dict[str, str]],
    selected_embed: str,
    selected_llm: str,
    ollama_url: str,
    active_embed_dim: Optional[int],
    indexed_points: int,
    source_summary_label: str,
    spinner_label: Optional[str] = None,
):
    """Shared audit execution path reused identically by Beginner & Advanced workflows."""
    index = get_compliance_index(selected_embed, COLLECTION_NAME)
    llm = get_ollama_llm(selected_llm, ollama_url)
    if len(prepared_items) == 1:
        msg = spinner_label or f"Executing full-corpus hybrid retrieval & local audit ({selected_llm})..."
        with st.spinner(msg):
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
        st.toast(f"Check saved (#{res['audit_id']})", icon="✅")
    else:
        progress_bar = st.progress(0.0, text="Starting compliance check across items...")
        batch_out = ComplianceAuditEngine.run_batch_audit(
            items=prepared_items,
            index=index,
            llm=llm,
            total_indexed_points=indexed_points,
            selected_llm=selected_llm,
            selected_embed=selected_embed,
            active_embed_dim=active_embed_dim,
            progress_callback=lambda s, t, ttl: progress_bar.progress(s / t, text=f"Checking ({s}/{t}): {ttl}..."),
            save_to_db=True,
        )
        progress_bar.progress(1.0, text="✓ Compliance check completed.")
        st.session_state["last_audit_view"] = {
            "mode": "batch",
            "batch_out": batch_out,
            "source_summary_label": source_summary_label,
        }


def _execute_drift_sweep(
    selected_embed: str,
    selected_llm: str,
    ollama_url: str,
    active_embed_dim: Optional[int],
    indexed_points: int,
):
    """Shared regulatory change / drift sweep execution handler."""
    index = get_compliance_index(selected_embed, COLLECTION_NAME)
    llm = get_ollama_llm(selected_llm, ollama_url)
    sweep_items = [{"title": f"Drift Scan: {info['title']}", "text": info["text"]} for info in DRIFT_PRESETS.values()]
    progress = st.progress(0.0, text="Checking policy updates...")
    sweep_res = ComplianceAuditEngine.run_batch_audit(
        items=sweep_items,
        index=index,
        llm=llm,
        total_indexed_points=indexed_points,
        selected_llm=selected_llm,
        selected_embed=selected_embed,
        active_embed_dim=active_embed_dim,
        progress_callback=lambda s, t, ttl: progress.progress(s / t, text=f"Screening ({s}/{t}): {ttl}..."),
        save_to_db=True,
    )
    progress.progress(1.0, text="✓ Policy change scan completed.")
    st.session_state["last_drift_sweep_view"] = {
        "sweep_res": sweep_res,
        "selected_llm": selected_llm,
        "selected_embed": selected_embed,
        "active_embed_dim": active_embed_dim,
    }


def _execute_single_drift(
    eval_text: str,
    title: str,
    selected_embed: str,
    selected_llm: str,
    ollama_url: str,
    active_embed_dim: Optional[int],
    indexed_points: int,
):
    """Shared single benchmark / policy-change check execution handler."""
    with st.spinner("Checking your policies against this update..."):
        index = get_compliance_index(selected_embed, COLLECTION_NAME)
        llm = get_ollama_llm(selected_llm, ollama_url)
        res = ComplianceAuditEngine.run_single_audit(
            regulation_text=eval_text,
            regulation_title=title,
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
        st.toast(f"Check saved (#{res['audit_id']})", icon="✅")


def _status_pill_html(status: str, beginner: bool = False) -> str:
    """Render standardized semantic pill badge for compliance status (Beginner or Advanced phrasing)."""
    s = str(status or "").upper()
    if s == "COMPLIANT":
        lbl = "✓ Requirements Met" if beginner else "✓ COMPLIANT"
        return f'<span class="mi-pill mi-pill-ok">{lbl}</span>'
    if s == "NON_COMPLIANT":
        lbl = "✕ Issues Found" if beginner else "✕ NON-COMPLIANT"
        return f'<span class="mi-pill mi-pill-fail">{lbl}</span>'
    lbl = "⚠ Needs Review" if beginner else "⚠ INSUFFICIENT EVIDENCE"
    return f'<span class="mi-pill mi-pill-warn">{lbl}</span>'


def _resolve_finding_status(finding: dict, fallback_status: str) -> str:
    """Resolve one finding's normalized verdict status safely for UI cards and history views."""
    explicit = compliance_core._normalize_verdict_label(
        (finding or {}).get("clause_status") or (finding or {}).get("status")
    )
    if explicit:
        return explicit
    return compliance_core._normalize_verdict_label(fallback_status) or "INSUFFICIENT_EVIDENCE"


def _format_finding_action_text(f_status: str, raw_action: Any, beginner: bool = False) -> Optional[str]:
    """Return consistent finding-level remediation text or compliant no-change confirmation."""
    act = str(raw_action or "").strip()
    if f_status == "COMPLIANT" and compliance_core._is_non_breach_action(act):
        return (
            "No changes needed — your policy already meets this requirement."
            if beginner
            else "None (policy satisfies this requirement)"
        )
    if act and act.lower() not in ("none", "n/a", "null"):
        return act
    return None


def _risk_pill_html(risk: str) -> str:
    """Render standardized risk severity pill."""
    r = str(risk or "MEDIUM").upper()
    cls = "mi-pill-fail" if r == "CRITICAL" else ("mi-pill-warn" if r == "HIGH" else ("mi-pill-info" if r == "MEDIUM" else "mi-pill-ok"))
    return f'<span class="mi-pill {cls}">⬡ {html.escape(r)}</span>'


def check_and_render_readiness(
    indexed_points: int,
    is_index_compatible: bool,
    compat_msg: str,
    ollama_reachable: bool,
    ollama_url: str,
    model_available: bool,
    selected_llm: str,
    embed_err: Optional[str],
    interface_mode: str = "advanced",
) -> bool:
    """Validate backend readiness and render mode-appropriate alerts when blocked."""
    is_beginner = interface_mode == "beginner"
    if indexed_points == 0:
        if is_beginner:
            st.warning("⚠ Workspace Ready — Upload your policy documents in **▤ My Policies** and click **Update Policy Search** before running a check.")
        else:
            st.warning("⚠ Vector Index Empty — Upload policy documents in **▤ Policy Library** and click **Rebuild Vector Index** before running audits.")
        return False
    if not is_index_compatible:
        if is_beginner:
            st.warning(f"⚠ Policy Search Needs Update — Open **▤ My Policies** and click **Update Policy Search**. ({compat_msg})")
        else:
            st.warning(f"⚠ Index Incompatible — {compat_msg}")
        return False
    if not ollama_reachable:
        if is_beginner:
            st.error("✕ AI Service Disconnected — Start the local AI service (Ollama) on your computer to run document checks.")
        else:
            st.error(f"✕ Ollama Disconnected — Start local Ollama service at `{ollama_url}`.")
        return False
    if not model_available:
        if is_beginner:
            st.warning(f"⚠ AI Model Unavailable — Model `{selected_llm}` is not installed locally.")
        else:
            st.warning(f"⚠ LLM Model Unavailable — Model `{selected_llm}` is not installed in Ollama.")
        return False
    if embed_err is not None:
        if is_beginner:
            st.error(f"✕ Document Search Unavailable — {embed_err}")
        else:
            st.error(f"✕ Embedding Model Unavailable — {embed_err}")
        return False
    return True


@st.cache_data(ttl=120, max_entries=64, show_spinner=False)
def _cached_generate_report(
    export_format: str,
    scope: str,
    audit_id: Optional[int],
    audit_ids_key: tuple,
    records_sig: tuple,
    report_title: Optional[str],
    db_path: str,
    db_mtime_ns: int,
    _records_ref: Optional[List[Dict[str, Any]]] = None,
) -> bytes | str:
    """Cache ReportLab/CSV/JSON report generation across UI reruns, invalidated atomically by DB mtime."""
    return audit_db.generate_report(
        export_format=export_format,
        scope=scope,
        audit_id=audit_id,
        audit_ids=list(audit_ids_key) if audit_ids_key else None,
        records=_records_ref,
        report_title=report_title,
        db_path=db_path,
    )


def _get_cached_export(
    export_format: str,
    scope: str,
    audit_id: Optional[int] = None,
    audit_ids: Optional[List[int]] = None,
    records: Optional[List[Dict[str, Any]]] = None,
    report_title: Optional[str] = None,
) -> bytes | str:
    db_path = audit_db.DEFAULT_DB_PATH
    try:
        db_mtime_ns = os.stat(db_path).st_mtime_ns
    except OSError:
        db_mtime_ns = 0
    ids_key = tuple(audit_ids) if audit_ids else ()
    rec_sig = (
        tuple((r.get("id"), r.get("timestamp"), r.get("status"), len(r.get("findings") or [])) for r in records)
        if records is not None
        else ()
    )
    return _cached_generate_report(
        export_format=export_format,
        scope=scope,
        audit_id=audit_id,
        audit_ids_key=ids_key,
        records_sig=rec_sig,
        report_title=report_title,
        db_path=db_path,
        db_mtime_ns=db_mtime_ns,
        _records_ref=records,
    )


@st.cache_data(ttl=120, max_entries=32, show_spinner=False)
def _cached_policy_preview(file_path: str, mtime_ns: int, max_chars: int = 2000) -> str:
    """Cache policy text/PDF preview extraction per file modification timestamp."""
    return extract_text_from_file(file_path)[:max_chars]


def _get_policy_preview(file_path: str, max_chars: int = 2000) -> str:
    try:
        mtime_ns = os.stat(file_path).st_mtime_ns
    except OSError:
        mtime_ns = 0
    return _cached_policy_preview(file_path, mtime_ns, max_chars=max_chars)


def render_unified_export_bar(
    scope: str,
    key_prefix: str,
    audit_id: Optional[int] = None,
    audit_ids: Optional[List[int]] = None,
    records: Optional[List[Dict[str, Any]]] = None,
    report_title: Optional[str] = None,
):
    """Render synchronized PDF, CSV, and JSON download actions preserving exact backend behavior."""
    stable_tag = (
        str(audit_id)
        if audit_id is not None
        else ("_".join(map(str, audit_ids[:3])) if audit_ids else datetime.now().strftime("%Y%m%d"))
    )
    c_pdf, c_csv, c_json = st.columns(3)

    with c_pdf:
        pdf_eligible = True
        ineligible_msg = ""
        pdf_label = "↗ Export PDF Report"
        if scope == "single" and audit_id is not None:
            rec = audit_db.get_audit_by_id(audit_id)
            pdf_eligible, ineligible_msg = audit_db.is_certificate_eligible(rec)
            if rec and rec.get("status") == "COMPLIANT":
                pdf_label = "▣ Download Certificate (PDF)"
            elif rec and rec.get("status") == "NON_COMPLIANT":
                pdf_label = "▣ Discrepancy Report (PDF)"

        if not pdf_eligible:
            st.button(
                "⚠ Certificate Unavailable (Incomplete)",
                disabled=True,
                key=f"{key_prefix}_pdf_disabled",
                help=ineligible_msg,
                width="stretch",
            )
        else:
            try:
                pdf_bytes = _get_cached_export(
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
                    type="primary",
                    key=f"{key_prefix}_pdf",
                    width="stretch",
                )
            except Exception as err:
                st.error(f"PDF generation error: {err}")

    with c_csv:
        try:
            csv_text = _get_cached_export(
                export_format="csv",
                scope=scope,
                audit_id=audit_id,
                audit_ids=audit_ids,
                records=records,
            )
            st.download_button(
                label="↗ Export CSV",
                data=csv_text,
                file_name=f"compliance_{scope}_{stable_tag}.csv",
                mime="text/csv",
                type="secondary",
                key=f"{key_prefix}_csv",
                width="stretch",
            )
        except Exception as err:
            st.error(f"CSV generation error: {err}")

    with c_json:
        try:
            json_text = _get_cached_export(
                export_format="json",
                scope=scope,
                audit_id=audit_id,
                audit_ids=audit_ids,
                records=records,
            )
            st.download_button(
                label="↗ Export JSON",
                data=json_text,
                file_name=f"compliance_{scope}_{stable_tag}.json",
                mime="application/json",
                type="secondary",
                key=f"{key_prefix}_json",
                width="stretch",
            )
        except Exception as err:
            st.error(f"JSON generation error: {err}")


def render_report_action_panel(
    scope: str,
    key_prefix: str,
    panel_title: str,
    panel_desc: str,
    audit_id: Optional[int] = None,
    audit_ids: Optional[List[int]] = None,
    records: Optional[List[Dict[str, Any]]] = None,
    report_title: Optional[str] = None,
):
    """Elevated right-hand export panel giving PDF/Certificate clear primary hierarchy over CSV/JSON."""
    stable_tag = (
        str(audit_id)
        if audit_id is not None
        else ("_".join(map(str, audit_ids[:3])) if audit_ids else datetime.now().strftime("%Y%m%d"))
    )
    with st.container(border=True):
        st.markdown(
            f"<div class='mi-section-title'>{ui_theme.lucide_svg('download', '#3B82F6', 16)} {html.escape(panel_title)}</div>",
            unsafe_allow_html=True,
        )
        st.caption(panel_desc)

        pdf_eligible = True
        ineligible_msg = ""
        pdf_label = "↗ Generate & Download PDF Report"
        if scope == "single" and audit_id is not None:
            rec = audit_db.get_audit_by_id(audit_id)
            pdf_eligible, ineligible_msg = audit_db.is_certificate_eligible(rec)
            if rec and rec.get("status") == "COMPLIANT":
                pdf_label = "▣ Download Compliance Certificate (PDF)"
            elif rec and rec.get("status") == "NON_COMPLIANT":
                pdf_label = "▣ Download Discrepancy Report (PDF)"

        if not pdf_eligible:
            st.button(
                "⚠ Certificate Disabled (Incomplete Audit)",
                disabled=True,
                key=f"{key_prefix}_panel_pdf_disabled",
                help=ineligible_msg,
                width="stretch",
            )
            st.caption(ineligible_msg)
        else:
            try:
                pdf_bytes = _get_cached_export(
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
                    type="primary",
                    key=f"{key_prefix}_panel_pdf",
                    width="stretch",
                )
            except Exception as err:
                st.error(f"PDF export error: {err}")

        st.markdown("<hr class='mi-divider'>", unsafe_allow_html=True)
        st.caption("Structured Data Formats")
        d1, d2 = st.columns(2)
        with d1:
            try:
                csv_text = _get_cached_export(
                    export_format="csv",
                    scope=scope,
                    audit_id=audit_id,
                    audit_ids=audit_ids,
                    records=records,
                )
                st.download_button(
                    label="↗ Export CSV",
                    data=csv_text,
                    file_name=f"compliance_{scope}_{stable_tag}.csv",
                    mime="text/csv",
                    type="secondary",
                    key=f"{key_prefix}_panel_csv",
                    width="stretch",
                )
            except Exception as err:
                st.error(f"CSV error: {err}")
        with d2:
            try:
                json_text = _get_cached_export(
                    export_format="json",
                    scope=scope,
                    audit_id=audit_id,
                    audit_ids=audit_ids,
                    records=records,
                )
                st.download_button(
                    label="↗ Export JSON",
                    data=json_text,
                    file_name=f"compliance_{scope}_{stable_tag}.json",
                    mime="application/json",
                    type="secondary",
                    key=f"{key_prefix}_panel_json",
                    width="stretch",
                )
            except Exception as err:
                st.error(f"JSON error: {err}")


def render_compliance_report(
    structured_res: dict,
    verified_findings: list[dict],
    selected_llm: str,
    selected_embed: str,
    active_embed_dim: int | None,
    evidence_summary: Optional[dict] = None,
    audit_id: Optional[int] = None,
):
    """Render structured Evidence-Based Compliance Results (compatible with unit tests)."""
    status = structured_res.get("status", "INSUFFICIENT_EVIDENCE")
    ev_summary = evidence_summary or summarize_evidence_quality(verified_findings)
    risk_tier = ui_theme.classify_record_risk({"status": status, "findings": verified_findings, "reason": structured_res.get("reason", "")})

    with st.container(border=True):
        # Section 1: Compliance Summary
        st.subheader("Compliance Summary")
        if status == "NON_COMPLIANT":
            st.error("⚠️ Audit Verdict: NON-COMPLIANT")
        elif status == "COMPLIANT":
            st.success("✅ Audit Verdict: COMPLIANT")
        else:
            st.warning("⚠️ Audit Verdict: INSUFFICIENT EVIDENCE")

        st.write(structured_res.get("reason", "N/A"))

        # Section 2: Risk Overview & Evidence Confidence
        st.divider()
        st.markdown("#### Risk Overview & Evidence Verification")
        r_c1, r_c2, r_c3 = st.columns(3)
        r_c1.metric("Risk Classification", risk_tier)
        r_c2.metric("Evidence Confidence", f"{ev_summary.get('evidence_confidence_pct', 100.0)}%")
        r_c3.metric("Verified Citations", f"{ev_summary.get('verified_count', 0)} / {ev_summary.get('total_findings', 0)}")
        if audit_id:
            st.caption(f"Recorded as Audit **#{audit_id}** • Partial: {ev_summary.get('partial_count', 0)} • Unverified: {ev_summary.get('unverified_count', 0)}")

        # Section 3 & 4: Compliance Findings & Evidence Verification
        st.divider()
        st.markdown("#### Compliance Findings & Citation Verification")
        if not verified_findings:
            st.info(structured_res.get("reason", "No specific policy discrepancy findings identified."))
        else:
            for idx, finding in enumerate(verified_findings):
                with st.container(border=True):
                    prov = finding.get("regulatory_provision", "Regulatory Requirement")
                    src_doc = finding.get("source_document", "Internal Policy Context")
                    pg_num = finding.get("page_number")
                    pg_tag = f", Page {pg_num}" if pg_num else ""
                    attr_note = ""
                    if finding.get("attribution_status") == "corrected":
                        attr_note = " *(source auto-corrected from evidence chunk)*"
                    elif finding.get("attribution_status") == "auto_resolved":
                        attr_note = " *(source resolved from chunk)*"
                    f_status = _resolve_finding_status(finding, status)
                    st.markdown(
                        f"**Finding #{idx+1}: {html.escape(str(prov))}** `({html.escape(str(src_doc))}{pg_tag})`{attr_note} &nbsp; {_status_pill_html(f_status)}",
                        unsafe_allow_html=True,
                    )

                    is_verified = finding.get("is_verified", True)
                    ver_note = finding.get("verification_note", "")
                    if is_verified:
                        st.caption(f"✓ Verification: {ver_note}")
                    else:
                        st.warning(f"⚠ Verification: {ver_note}")

                    quote = finding.get("exact_quotation") or finding.get("conflicting_text") or "None"
                    if str(quote).strip().lower() not in ("none", "n/a", ""):
                        st.info(f'"{quote}"')
                    else:
                        st.caption("No verbatim policy quotation cited.")

                    st.write(f"**Discrepancy Analysis:** {finding.get('discrepancy') or finding.get('reason') or 'N/A'}")
                    f_act_txt = _format_finding_action_text(f_status, finding.get("recommended_action"), beginner=False)
                    st.write(f"**Corrective Action:** {f_act_txt or 'None'}")
                    if finding.get("confidence_assessment"):
                        st.caption(f"Assessment: {finding.get('confidence_assessment')}")

        # Section 6: Corrective Recommendations
        st.divider()
        st.markdown("#### Corrective Recommendations")
        st.info(structured_res.get("recommended_action", "None"))

        dim_str = f"{active_embed_dim}-dim" if active_embed_dim else "N/A"
        st.caption(f"ENGINE: {selected_llm} | EMBEDDING: {selected_embed} ({dim_str})")
        st.caption(f"⚖ {structured_res.get('limitations', 'Automated screening; requires legal counsel review.')}")


def render_policy_citations_panel(
    retrieved_nodes: List[Any],
    retrieval_stats: Dict[str, Any],
    timings: Dict[str, Any],
    selected_llm: str,
):
    """Section 5: Expandable Policy Citations & Hybrid Retrieval Telemetry."""
    if retrieved_nodes:
        docs_count = len(retrieval_stats.get("unique_documents_scanned", []))
        sent_chunks = retrieval_stats.get("chunks_sent_to_llm", len(retrieved_nodes))
        prompt_cov = retrieval_stats.get("prompt_coverage_pct", retrieval_stats.get("corpus_coverage_pct", 100.0))
        with st.expander(f"▤ Policy Citations & Retrieved Context ({len(retrieved_nodes)} chunks across {docs_count} documents)", expanded=False):
            st.caption(
                f"Hybrid Full-Corpus Ranking (75% Semantic Cosine + 25% Regulatory Term Overlap) • "
                f"Retrieved: {retrieval_stats.get('corpus_coverage_pct', 100.0)}% • "
                f"Analyzed by LLM: {sent_chunks}/{len(retrieved_nodes)} chunks ({prompt_cov}%)"
            )
            if retrieval_stats.get("context_truncated"):
                st.warning(
                    f"⚠ Context window budget included {sent_chunks} of {len(retrieved_nodes)} ranked chunks; "
                    f"lower-ranked chunks were excluded from the prompt."
                )
            for i, node in enumerate(retrieved_nodes):
                sem = getattr(node, "score", None)
                meta = getattr(getattr(node, "node", node), "metadata", {}) or {}
                hyb = meta.get("_hybrid_score", getattr(node, "hybrid_score", None))
                matched = meta.get("_matched_terms", getattr(node, "matched_terms", []))
                doc_name = meta.get("file_name", f"Chunk {i + 1}")
                pg_num = meta.get("page_number")
                pg_lbl = f" (Page {pg_num})" if pg_num else ""
                parts = []
                if hyb is not None:
                    parts.append(f"Hybrid: {hyb:.4f}")
                if sem is not None:
                    parts.append(f"Semantic: {sem:.4f}")
                if matched:
                    parts.append(f"Terms: {', '.join(matched[:4])}")
                score_str = f" ({' | '.join(parts)})" if parts else ""
                st.markdown(f"**{html.escape(doc_name + pg_lbl)}**{html.escape(score_str)}")
                st.text(node.get_content())

    with st.expander("⏱ Execution Telemetry Breakdown", expanded=False):
        st.caption(
            f"Retrieval & ranking: {timings.get('retrieval_s', 0)}s | "
            f"Local LLM reasoning: {timings.get('llm_s', 0)}s | "
            f"Citation verification: {timings.get('verify_s', 0)}s | "
            f"Total: {timings.get('total_s', 0)}s | Model: {selected_llm}"
        )


def render_beginner_compliance_results(
    structured_res: dict,
    verified_findings: list[dict],
    retrieved_nodes: Optional[List[Any]] = None,
    retrieval_stats: Optional[Dict[str, Any]] = None,
    evidence_summary: Optional[dict] = None,
    audit_id: Optional[int] = None,
):
    """Beginner-friendly grounded compliance result presentation (preserves exact audit truth & serious risks)."""
    status = str(structured_res.get("status", "INSUFFICIENT_EVIDENCE")).upper()
    risk_tier = ui_theme.classify_record_risk({"status": status, "findings": verified_findings, "reason": structured_res.get("reason", "")})

    with st.container(border=True):
        if status == "COMPLIANT":
            st.success("✅ **Requirements Met** — Your policies align with this rule.")
        elif status == "NON_COMPLIANT":
            if risk_tier in ("CRITICAL", "HIGH"):
                st.error(f"⚠️ **Issues Found ({risk_tier.title()} Priority)** — Conflicts detected between this rule and your policies.")
            else:
                st.error("⚠️ **Issues Found** — Potential gaps detected between this rule and your policies.")
        else:
            st.warning("⚠️ **Needs Review** — There was not enough matching policy detail to give a clear pass or fail.")

        st.write(structured_res.get("reason", "No summary available."))

        rec_action = structured_res.get("recommended_action")
        if rec_action and str(rec_action).strip().lower() not in ("none", "n/a", ""):
            st.markdown("#### Suggested Actions")
            st.info(rec_action)

        st.markdown("#### Supporting Evidence & Findings")
        if not verified_findings:
            st.caption("No specific policy passages were flagged individually.")
        else:
            for idx, finding in enumerate(verified_findings):
                prov = finding.get("regulatory_provision", "Checked Rule")
                src_doc = finding.get("source_document", "Your Policy")
                pg_num = finding.get("page_number")
                pg_suffix = f", Page {pg_num}" if pg_num else ""
                quote = finding.get("exact_quotation") or finding.get("conflicting_text") or ""
                is_verified = finding.get("is_verified", True)
                with st.container(border=True):
                    f_status = _resolve_finding_status(finding, status)
                    st.markdown(
                        f"**{idx + 1}. {html.escape(str(prov))}** &nbsp; {_status_pill_html(f_status, beginner=True)}",
                        unsafe_allow_html=True,
                    )
                    if quote and str(quote).strip().lower() not in ("none", "n/a", ""):
                        st.info(f'Supporting Evidence ({src_doc}{pg_suffix}): "{quote}"')
                    st.write(finding.get("discrepancy") or finding.get("reason") or "See summary above.")
                    f_act_txt = _format_finding_action_text(f_status, finding.get("recommended_action"), beginner=True)
                    if f_act_txt:
                        st.caption(f"Suggested Action: {f_act_txt}")
                    if not is_verified:
                        st.warning(f"Note: {finding.get('verification_note', 'Citation could not be matched verbatim.')}")

        with st.expander("Technical & Original Citation Details", expanded=False):
            ev = evidence_summary or summarize_evidence_quality(verified_findings)
            st.caption(
                f"Official Status: {status} | Risk Tier: {risk_tier} | "
                f"Verified Citations: {ev.get('verified_count', 0)}/{ev.get('total_findings', 0)} "
                + (f"| Saved Check ID: #{audit_id}" if audit_id else "")
            )
            if verified_findings:
                for f in verified_findings:
                    st.caption(f"• Source: `{f.get('source_document', 'Context')}` — {f.get('verification_note', '')}")
            if retrieved_nodes:
                docs_count = len((retrieval_stats or {}).get("unique_documents_scanned", []))
                st.caption(f"Checked across {len(retrieved_nodes)} policy section(s) from {docs_count} document(s).")
                for i, node in enumerate(retrieved_nodes[:6]):
                    meta = getattr(getattr(node, "node", node), "metadata", {}) or {}
                    doc_name = meta.get("file_name", f"Policy Excerpt {i + 1}")
                    st.markdown(f"**{html.escape(doc_name)}**")
                    st.text(node.get_content()[:900])


# --- Workspace 1: ◈ Overview / Home ---

def render_beginner_overview():
    """Simplified Beginner Home workspace: clear posture summary, health score, recent checks, and direct actions."""
    records = audit_db.get_audit_records(limit=1000)
    health_stats = audit_db.calculate_health_score()
    analytics = ui_theme.compute_dashboard_analytics(records, health_stats)

    h_col, a1_col, a2_col = st.columns([3.2, 1.25, 1.05], gap="small")
    with h_col:
        ui_theme.render_page_header(
            kicker="AI COMPLIANCE INTELLIGENCE",
            title="Compliance Check Home",
            subtitle="Check your policies against rules, spot gaps early, and download clear reports.",
            icon_name="grid",
        )
    with a1_col:
        st.write("")
        st.button(
            "◎ Check a Document",
            type="primary",
            on_click=_navigate_to,
            args=("audit",),
            width="stretch",
            key="beg_home_btn_check",
        )
    with a2_col:
        st.write("")
        st.button(
            "▣ Reports",
            type="secondary",
            on_click=_navigate_to,
            args=("reports",),
            width="stretch",
            key="beg_home_btn_reports",
        )

    ui_theme.render_kpi_strip([
        {
            "label": "Total Audits",
            "value": analytics["total_audits"],
            "desc": "Checks completed so far",
            "accent": "#4F83E8",
            "icon": "activity",
        },
        {
            "label": "Compliant Findings",
            "value": analytics["compliant_findings"],
            "desc": "Rules your policies meet",
            "accent": "#10B981",
            "icon": "check",
        },
        {
            "label": "Issues Found",
            "value": analytics["non_compliant_findings"],
            "desc": "Gaps needing policy updates",
            "accent": "#EF4444",
            "icon": "x",
        },
        {
            "label": "High-Risk Findings",
            "value": analytics["high_risk_findings"],
            "desc": "Priority risks to address",
            "accent": "#F59E0B",
            "icon": "risk",
        },
    ])

    col_h, col_r = st.columns([1.05, 1.45], gap="large")
    with col_h:
        with st.container(border=True):
            ui_theme.render_beginner_health_summary(health_stats, analytics)
            st.write("")
            c_b1, c_b2 = st.columns(2, gap="small")
            with c_b1:
                st.button(
                    "⌘ Results & Insights",
                    type="secondary",
                    on_click=_navigate_to,
                    args=("analytics",),
                    width="stretch",
                    key="beg_home_btn_insights",
                )
            with c_b2:
                st.button(
                    "▤ My Policies",
                    type="secondary",
                    on_click=_navigate_to,
                    args=("policies",),
                    width="stretch",
                    key="beg_home_btn_policies",
                )

    with col_r:
        with st.container(border=True):
            top_l, top_r = st.columns([3.0, 1.4])
            with top_l:
                st.markdown(
                    f"<div class='mi-section-title'>{ui_theme.lucide_svg('report', '#35BFCB', 15)} Recent Checks</div>",
                    unsafe_allow_html=True,
                )
            with top_r:
                st.button(
                    "View All Checks →",
                    type="secondary",
                    on_click=_navigate_to,
                    args=("analytics",),
                    width="stretch",
                    key="beg_home_btn_all",
                )
            if not records:
                st.info("No checks have been run yet. Click **Check a Document** to run your first check.")
            else:
                ui_theme.render_beginner_recent_checks(records, max_rows=3)


def render_advanced_overview():
    """Executive Enterprise GRC Overview backed 100% by real SQLite records."""
    records = audit_db.get_audit_records(limit=1000)
    health_stats = audit_db.calculate_health_score()
    analytics = ui_theme.compute_dashboard_analytics(records, health_stats)
    last_ts = records[0]["timestamp"] if records else "No audits yet"

    # Header Bar matching reference: Kicker + Product Title + Calendar Last Updated + Refresh
    hdr_col, ts_col, ref_col = st.columns([3.55, 1.35, 0.85], gap="small")
    with hdr_col:
        ui_theme.render_html(
            """
            <div class="adv-ov-hdr">
                <div class="adv-ov-kicker">OVERVIEW</div>
                <div class="adv-ov-title">AI Compliance Intelligence</div>
                <p class="adv-ov-sub">Monitor compliance. Detect risks. Verify evidence.</p>
            </div>
            """
        )
    with ts_col:
        st.write("")
        ui_theme.render_html(
            f"""
            <div class="adv-ts-card">
                {ui_theme.lucide_svg("calendar", "#94A3B8", 16)}
                <div>
                    <div class="adv-ts-lbl">Last Updated</div>
                    <div class="adv-ts-val">{html.escape(str(last_ts))}</div>
                </div>
            </div>
            """
        )
    with ref_col:
        st.write("")
        if st.button("⟳ Refresh", type="secondary", key="ov_btn_refresh", width="stretch"):
            st.rerun()

    # Row 1: 4 Tinted Horizontal KPI Cards
    ui_theme.render_advanced_kpi_strip([
        {
            "label": "Total Audits",
            "value": analytics["total_audits"],
            "desc": "Regulatory evaluations performed",
            "accent": "#8B7BEA",
            "icon": "layers",
            "bg_tint": "linear-gradient(135deg, rgba(99, 102, 241, 0.14), rgba(21, 31, 50, 0.94))",
            "border_tint": "rgba(129, 140, 248, 0.25)",
            "circle_bg": "rgba(99, 102, 241, 0.16)",
        },
        {
            "label": "Compliant Findings",
            "value": analytics["compliant_findings"],
            "desc": "Audits meeting policy requirements",
            "accent": "#10B981",
            "icon": "check",
            "bg_tint": "linear-gradient(135deg, rgba(16, 185, 129, 0.14), rgba(21, 31, 50, 0.94))",
            "border_tint": "rgba(16, 185, 129, 0.26)",
            "circle_bg": "rgba(16, 185, 129, 0.16)",
        },
        {
            "label": "Non-Compliant Findings",
            "value": analytics["non_compliant_findings"],
            "desc": "Audits with policy violations",
            "accent": "#EF4444",
            "icon": "x",
            "bg_tint": "linear-gradient(135deg, rgba(239, 68, 68, 0.13), rgba(21, 31, 50, 0.94))",
            "border_tint": "rgba(239, 68, 68, 0.26)",
            "circle_bg": "rgba(239, 68, 68, 0.16)",
        },
        {
            "label": "High-Risk Findings",
            "value": analytics["high_risk_findings"],
            "desc": "Critical or high-severity issues",
            "accent": "#F59E0B",
            "icon": "alert",
            "bg_tint": "linear-gradient(135deg, rgba(245, 158, 11, 0.13), rgba(21, 31, 50, 0.94))",
            "border_tint": "rgba(245, 158, 11, 0.26)",
            "circle_bg": "rgba(245, 158, 11, 0.16)",
        },
    ])

    # Row 2: [Compliance Health & Evidence | Risk Distribution Donut | Audit Risk Trend]
    c_health, c_risk, c_trend = st.columns([1.45, 1.0, 1.0], gap="medium")

    with c_health:
        with st.container(border=True):
            ui_theme.render_advanced_health_panel(health_stats, analytics)

    with c_risk:
        with st.container(border=True):
            ui_theme.render_risk_donut_panel(analytics)

    with c_trend:
        with st.container(border=True):
            ui_theme.render_html(
                f"<div class='grc-card-title' style='margin-bottom:6px;'><span class='grc-card-title-left'>{ui_theme.lucide_svg('trend', '#8B7BEA', 15)}<span>Audit Risk Trend</span></span></div>"
            )
            if not analytics["trend_rows"]:
                st.info("Run audits to view trend.")
            else:
                st.altair_chart(ui_theme.build_advanced_risk_trend_chart(analytics["trend_rows"], height=176), width="stretch")

    # Row 3: Recent Audit Activity Custom 6-Col HTML Table + Compact Record Inspector
    with st.container(border=True):
        top_l, top_r = st.columns([3.8, 1.15])
        with top_l:
            ui_theme.render_html(
                f"<div class='mi-section-title'>{ui_theme.lucide_svg('report', '#8B7BEA', 15)} Recent Audit Activity</div>"
            )
        with top_r:
            st.button(
                "View All Audits →",
                type="primary",
                on_click=_navigate_to,
                args=("analytics",),
                width="stretch",
                key="ov_btn_full_ledger",
            )

        if not records:
            st.info("No audit records found. Start an evaluation in **Compliance Audit**.")
        else:
            ui_theme.render_advanced_activity_table(records, max_rows=5)
            st.write("")
            v_col1, v_col2 = st.columns([2.2, 1.0], gap="medium")
            with v_col1:
                selected_id = st.selectbox(
                    "View Audit Action — Inspect & Export Record",
                    options=[r["id"] for r in records[:15]],
                    format_func=lambda aid: next(
                        (f"Audit #{x['id']} — {x.get('regulation_title', 'Check')[:58]} ({x['status']})" for x in records if x["id"] == aid),
                        str(aid),
                    ),
                    key="overview_inspect_id",
                )
            inspected = next((r for r in records if r["id"] == selected_id), None) or audit_db.get_audit_by_id(selected_id)
            if inspected:
                with v_col2:
                    st.markdown(
                        f"<div style='padding-top:26px; display:flex; gap:6px; justify-content:flex-end;'>"
                        f"{_status_pill_html(inspected['status'])} {_risk_pill_html(ui_theme.classify_record_risk(inspected))}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                st.caption(f"**Summary:** {inspected.get('reason', 'N/A')}")
                render_unified_export_bar(scope="single", audit_id=inspected["id"], key_prefix=f"ov_exp_{inspected['id']}")


# --- Workspace 2: ◎ Compliance Audit / Check a Document ---

def _sync_mode_reg_uploader(widget_key: str, uploader_label: str) -> List[Any]:
    """Render st.file_uploader while preserving uploaded regulatory docs across mode/workspace switches."""
    new_uploads = st.file_uploader(
        uploader_label,
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        key=widget_key,
    )
    prev_wk = st.session_state.get("last_uploader_widget_key")
    prev_pop = bool(st.session_state.get("last_uploader_populated", False))

    if new_uploads:
        st.session_state["last_uploader_widget_key"] = widget_key
        st.session_state["last_uploader_populated"] = True
        return _sync_and_resolve_staged_files(new_uploads)

    if prev_wk == widget_key and prev_pop:
        # User explicitly cleared files from this active uploader widget
        st.session_state["staged_reg_files"] = []
        st.session_state["staged_reg_files_sig"] = ()
        st.session_state["last_uploader_populated"] = False
        return []

    st.session_state["last_uploader_widget_key"] = widget_key
    st.session_state["last_uploader_populated"] = False
    resolved = _sync_and_resolve_staged_files(None)
    if resolved:
        c_msg, c_clr = st.columns([2.6, 1.0])
        with c_msg:
            st.caption(f"Retained **{len(resolved)}** uploaded document(s) in session.")
        with c_clr:
            if st.button("✕ Clear Files", key=f"{widget_key}_clr_staged", width="stretch"):
                st.session_state["staged_reg_files"] = []
                st.session_state["staged_reg_files_sig"] = ()
                st.rerun()
    return resolved


def _render_shared_audit_results_section(interface_mode: str):
    """Render persisted single or batch audit results appropriately for Beginner or Advanced mode."""
    persisted = st.session_state.get("last_audit_view")
    is_beginner = interface_mode == "beginner"

    if not persisted:
        if is_beginner:
            st.info("Choose a document or rule on the left and click **Run Compliance Check** to view your results here.")
        else:
            st.info("Configure document selection and initiate an audit to review structured findings, verified citations, and exportable certificates.")
        return

    if persisted["mode"] == "single":
        res = persisted["res"]
        if "raw_output" in res["structured_res"]:
            st.warning("⚠ The AI response needed recovery formatting. Review the summary carefully.")
        if is_beginner:
            render_beginner_compliance_results(
                structured_res=res["structured_res"],
                verified_findings=res["verified_findings"],
                retrieved_nodes=res.get("retrieved_nodes"),
                retrieval_stats=res.get("retrieval_stats"),
                evidence_summary=res["evidence_summary"],
                audit_id=res["audit_id"],
            )
            if res.get("audit_id"):
                st.markdown("#### Download Your Report")
                render_unified_export_bar(scope="single", audit_id=res["audit_id"], key_prefix=f"beg_single_exp_{res['audit_id']}")
        else:
            render_compliance_report(
                structured_res=res["structured_res"],
                verified_findings=res["verified_findings"],
                selected_llm=persisted["selected_llm"],
                selected_embed=persisted["selected_embed"],
                active_embed_dim=persisted["active_embed_dim"],
                evidence_summary=res["evidence_summary"],
                audit_id=res["audit_id"],
            )
            render_policy_citations_panel(
                retrieved_nodes=res["retrieved_nodes"],
                retrieval_stats=res["retrieval_stats"],
                timings=res["timings"],
                selected_llm=persisted["selected_llm"],
            )
            if res.get("audit_id"):
                st.markdown("#### ↗ Export Report & Certificate")
                render_unified_export_bar(scope="single", audit_id=res["audit_id"], key_prefix=f"single_exp_{res['audit_id']}")
    elif persisted["mode"] == "batch":
        batch_out = persisted["batch_out"]
        lbl = persisted["source_summary_label"]
        score = batch_out["batch_score_pct"]
        if is_beginner:
            with st.container(border=True):
                st.markdown(f"### Combined Check Summary · `{html.escape(lbl)}`")
                b1, b2, b3 = st.columns(3)
                b1.metric("Overall Pass Rate", f"{score}%")
                b2.metric("Requirements Met", batch_out["compliant_count"])
                b3.metric("Issues Found", batch_out["non_compliant_count"])
                render_unified_export_bar(
                    scope="batch",
                    audit_ids=batch_out["audit_ids"],
                    report_title=f"Compliance Report - {lbl}",
                    key_prefix=f"beg_batch_exp_{'_'.join(map(str, batch_out['audit_ids']))}",
                )
            for item_res in batch_out["results"]:
                st_val = item_res["status"]
                friendly = "Requirements Met" if st_val == "COMPLIANT" else ("Issues Found" if st_val == "NON_COMPLIANT" else "Needs Review")
                with st.expander(f"{item_res['regulation_title']} — {friendly}", expanded=(st_val == "NON_COMPLIANT")):
                    st.write(item_res["structured_res"].get("reason", ""))
                    if item_res["structured_res"].get("recommended_action"):
                        st.info(f"Suggested Action: {item_res['structured_res']['recommended_action']}")
        else:
            with st.container(border=True):
                st.markdown(f"### ▣ Batch Compliance Summary • `{html.escape(lbl)}`")
                b1, b2, b3, b4 = st.columns(4)
                b1.metric("Batch Score", f"{score}%")
                b2.metric("Compliant", batch_out["compliant_count"])
                b3.metric("Non-Compliant", batch_out["non_compliant_count"])
                b4.metric("Evidence Trust", f"{batch_out['evidence_summary']['evidence_confidence_pct']}%")
                st.caption(f"Evaluated {batch_out['total_count']} item(s) in {batch_out['total_latency_s']}s")
                render_unified_export_bar(
                    scope="batch",
                    audit_ids=batch_out["audit_ids"],
                    report_title=f"Batch Compliance Report - {lbl}",
                    key_prefix=f"batch_exp_{'_'.join(map(str, batch_out['audit_ids']))}",
                )

            for item_res in batch_out["results"]:
                st_val = item_res["status"]
                lat = item_res["timings"]["total_s"]
                with st.expander(f"{item_res['regulation_title']} — {st_val} ({lat}s)", expanded=(st_val == "NON_COMPLIANT")):
                    st.markdown(
                        f"{_status_pill_html(st_val)} &nbsp;|&nbsp; Audit **#{item_res['audit_id']}** &nbsp;|&nbsp; "
                        f"Evidence Confidence: **{item_res['evidence_summary']['evidence_confidence_pct']}%**",
                        unsafe_allow_html=True,
                    )
                    st.write(item_res["structured_res"].get("reason", ""))
                    if item_res["structured_res"].get("recommended_action"):
                        st.info(f"Remediation: {item_res['structured_res']['recommended_action']}")
                    for f in item_res["verified_findings"]:
                        icon = "✓" if f.get("is_verified", True) else "⚠"
                        f_status = _resolve_finding_status(f, st_val)
                        st.caption(f"{icon} [{f_status}] [{f.get('source_document')}] {f.get('discrepancy')}")


def render_beginner_audit(
    selected_embed: str,
    selected_llm: str,
    ollama_url: str,
    active_embed_dim: Optional[int],
    indexed_points: int,
    can_run: bool,
):
    """Beginner-friendly 3-step Check a Document flow: upload/select -> check -> plain-language results."""
    ui_theme.render_page_header(
        kicker="CHECK A DOCUMENT",
        title="Check a Document Against Your Policies",
        subtitle="Upload a rule document, paste text, or pick a standard check to see what matches and what needs fixing.",
        icon_name="shield",
    )

    prepared_items: List[Dict[str, str]] = []
    source_summary_label = "Compliance Check"

    col_step1, col_step2 = st.columns([1.02, 1.0], gap="large")
    with col_step1:
        with st.container(border=True):
            ui_theme.render_html('<span class="beg-guide-step">Step 1 · Choose Document or Rule</span>')
            src_labels = {
                "files": "▤ Upload a document (PDF, TXT, or MD)",
                "text": "✍️ Paste rules or clauses",
                "suite": "▣ Pick a standard compliance check",
            }
            if st.session_state.get("beg_input_source_radio") != st.session_state.get("staged_input_mode"):
                st.session_state["beg_input_source_radio"] = st.session_state["staged_input_mode"]

            input_mode = st.radio(
                "How would you like to provide the rules to check?",
                options=["files", "text", "suite"],
                format_func=lambda k: src_labels[k],
                key="beg_input_source_radio",
                on_change=lambda: st.session_state.update({"staged_input_mode": st.session_state["beg_input_source_radio"]}),
            )

            if input_mode == "files":
                st.caption("Upload one file or multiple files (PDF, TXT, or Markdown). Multiple files are checked automatically.")
                uploaded_reg_files = _sync_mode_reg_uploader("beg_reg_file_uploader", "Drop or browse your document(s)")
                if not uploaded_reg_files:
                    st.info("Select a document above to prepare your check.")
                else:
                    file_meta_rows = [
                        {"File": uf.name, "Size": format_file_size(getattr(uf, "size", 0))}
                        for uf in uploaded_reg_files
                    ]
                    st.dataframe(pd.DataFrame(file_meta_rows), width="stretch", hide_index=True)

                    strategy = st.session_state.get("staged_multi_strategy", "individual")
                    if len(uploaded_reg_files) > 1:
                        with st.expander("Additional batch options (multi-document checking)", expanded=False):
                            if st.session_state.get("beg_multi_strategy") != strategy:
                                st.session_state["beg_multi_strategy"] = strategy
                            strategy = st.radio(
                                "How should multiple uploaded documents be checked?",
                                options=["individual", "merge"],
                                format_func=lambda s: "Check each file separately (recommended)" if s == "individual" else "Combine all files into one combined check",
                                key="beg_multi_strategy",
                                on_change=lambda: st.session_state.update({"staged_multi_strategy": st.session_state["beg_multi_strategy"]}),
                            )

                    prepared_items = prepare_regulatory_items("files", uploaded_files=uploaded_reg_files, multi_file_strategy=strategy)
                    if len(prepared_items) == 1:
                        source_summary_label = prepared_items[0]["title"]
                    elif len(prepared_items) > 1:
                        source_summary_label = f"Multi-Document Check ({len(prepared_items)} files)"

            elif input_mode == "text":
                st.caption("Paste a law, vendor requirement, or rule set below. Separate multiple clauses with `---` if needed.")
                if st.session_state.get("beg_raw_text") != st.session_state.get("staged_raw_text"):
                    st.session_state["beg_raw_text"] = st.session_state["staged_raw_text"]
                raw_text = st.text_area(
                    "Rules or clauses to check",
                    height=220,
                    placeholder="Enter or paste your regulatory requirements or compliance rules here...",
                    key="beg_raw_text",
                    on_change=lambda: st.session_state.update({"staged_raw_text": st.session_state["beg_raw_text"]}),
                )
                prepared_items = prepare_regulatory_items("text", raw_text=raw_text)
                if len(prepared_items) > 1:
                    st.info(f"Detected **{len(prepared_items)} separate sections** (`---`). All sections will be checked.")
                    source_summary_label = f"Multi-Section Check ({len(prepared_items)} parts)"
                elif len(prepared_items) == 1:
                    source_summary_label = prepared_items[0]["title"]
            else:
                st.caption("Choose a pre-built set of common regulatory requirements to test against your policies.")
                suite_opts = list(BATCH_REGULATION_SUITES.keys())
                if st.session_state.get("beg_suite_choice") not in suite_opts:
                    cur_s = st.session_state.get("staged_suite_choice")
                    st.session_state["beg_suite_choice"] = cur_s if cur_s in suite_opts else (suite_opts[0] if suite_opts else "")
                suite_choice = st.selectbox(
                    "Choose a benchmark check",
                    options=suite_opts,
                    key="beg_suite_choice",
                    on_change=lambda: st.session_state.update({"staged_suite_choice": st.session_state["beg_suite_choice"]}),
                )
                prepared_items = prepare_regulatory_items("suite", suite_name=suite_choice)
                with st.expander("Preview what this check covers", expanded=False):
                    for it in prepared_items:
                        st.markdown(f"**{it['source_name']}**")
                        st.caption(it["text"][:320])
                source_summary_label = suite_choice

        with st.container(border=True):
            ui_theme.render_html('<span class="beg-guide-step">Step 2 · Run Compliance Check</span>')
            if prepared_items:
                st.caption(f"Ready to check **{len(prepared_items)}** item(s) against your saved policies.")
            else:
                st.caption("Add text or upload a document in Step 1 first.")
            btn_lbl = (
                f"◎ Run Compliance Check ({len(prepared_items)} items)"
                if len(prepared_items) > 1
                else "◎ Run Compliance Check"
            )
            if st.button(btn_lbl, type="primary" if can_run else "secondary", disabled=not can_run, key="btn_beg_run", width="stretch"):
                if not prepared_items:
                    st.error("Please upload a document or paste some rules in Step 1 before checking.")
                else:
                    try:
                        _execute_compliance_audit(
                            prepared_items=prepared_items,
                            selected_embed=selected_embed,
                            selected_llm=selected_llm,
                            ollama_url=ollama_url,
                            active_embed_dim=active_embed_dim,
                            indexed_points=indexed_points,
                            source_summary_label=source_summary_label,
                            spinner_label="Checking your policies carefully...",
                        )
                    except Exception as err:
                        st.error(f"Could not complete check: {err}")

    with col_step2:
        with st.container(border=True):
            ui_theme.render_html('<span class="beg-guide-step">Step 3 · Review Your Results</span>')
            _render_shared_audit_results_section("beginner")


def render_advanced_audit(
    selected_embed: str,
    selected_llm: str,
    ollama_url: str,
    active_embed_dim: Optional[int],
    indexed_points: int,
    can_run: bool,
):
    """3-Stage Enterprise Compliance Audit Workflow preserving all Single, Multi-Clause, Multi-PDF & Suite logic."""
    ui_theme.render_page_header(
        kicker="◎ COMPLIANCE AUDIT ENGINE",
        title="Three-Stage Regulatory Compliance Evaluation",
        subtitle="Full-corpus hybrid retrieval, deterministic local reasoning, and algorithmic citation verification.",
        icon_name="shield",
    )

    prepared_items: List[Dict[str, str]] = []
    source_summary_label = "Compliance Audit"

    col_config, col_exec = st.columns([1.05, 1.0], gap="large")

    with col_config:
        # STEP 01 — DOCUMENT SELECTION
        with st.container(border=True):
            st.markdown("<span class='mi-step-badge'>STEP 01 — DOCUMENT SELECTION</span>", unsafe_allow_html=True)
            adv_src_labels = {
                "text": "✍️ Direct Statutory Text / Clauses",
                "files": "▤ Upload Regulatory Documents (PDF / TXT / MD)",
                "suite": "▣ Curated Compliance Benchmark Suites",
            }
            if st.session_state.get("adv_input_source_radio") != st.session_state.get("staged_input_mode"):
                st.session_state["adv_input_source_radio"] = st.session_state["staged_input_mode"]

            input_source = st.radio(
                "Input Source",
                options=["text", "files", "suite"],
                format_func=lambda k: adv_src_labels[k],
                key="adv_input_source_radio",
                on_change=lambda: st.session_state.update({"staged_input_mode": st.session_state["adv_input_source_radio"]}),
            )

            if input_source == "text":
                st.caption("Supported: Plain legal text or multi-clause input separated by `---`.")
                if st.session_state.get("adv_raw_text") != st.session_state.get("staged_raw_text"):
                    st.session_state["adv_raw_text"] = st.session_state["staged_raw_text"]
                raw_text = st.text_area(
                    "Regulatory Mandate Text",
                    height=220,
                    placeholder="Enter or paste statutory clauses or compliance requirements here...",
                    key="adv_raw_text",
                    on_change=lambda: st.session_state.update({"staged_raw_text": st.session_state["adv_raw_text"]}),
                )
                prepared_items = prepare_regulatory_items("text", raw_text=raw_text)
                if len(prepared_items) > 1:
                    st.info(f"Detected **{len(prepared_items)} clauses** separated by `---` (Batch mode).")
                    source_summary_label = f"Multi-Clause Text ({len(prepared_items)} clauses)"
                elif len(prepared_items) == 1:
                    source_summary_label = prepared_items[0]["title"]

            elif input_source == "files":
                st.caption("Supported formats: `.pdf`, `.txt`, `.md` • Up to 2 GB • Single or multiple documents.")
                uploaded_reg_files = _sync_mode_reg_uploader("adv_reg_file_uploader", "Drag and drop regulatory document(s)")
                if not uploaded_reg_files:
                    st.info("Upload one or more regulatory files above to inspect metadata and run analysis.")
                else:
                    file_meta_rows = [
                        {"Document": uf.name, "Type": uf.name.split(".")[-1].upper(), "Size": format_file_size(getattr(uf, "size", 0))}
                        for uf in uploaded_reg_files
                    ]
                    st.dataframe(pd.DataFrame(file_meta_rows), width="stretch", hide_index=True)

                    strategy = st.session_state.get("staged_multi_strategy", "individual")
                    if len(uploaded_reg_files) > 1:
                        if st.session_state.get("adv_multi_pdf_strategy") != strategy:
                            st.session_state["adv_multi_pdf_strategy"] = strategy
                        strategy = st.radio(
                            "Multi-Document Evaluation Strategy",
                            options=["individual", "merge"],
                            format_func=lambda s: "Audit Each Document Separately (Batch)" if s == "individual" else "Merge & Audit All Documents Together",
                            key="adv_multi_pdf_strategy",
                            on_change=lambda: st.session_state.update({"staged_multi_strategy": st.session_state["adv_multi_pdf_strategy"]}),
                        )

                    prepared_items = prepare_regulatory_items("files", uploaded_files=uploaded_reg_files, multi_file_strategy=strategy)
                    if len(prepared_items) == 1:
                        edited_text = st.text_area(
                            f"Extracted Statutory Text ({prepared_items[0]['source_name']})",
                            value=prepared_items[0]["text"],
                            height=180,
                            key="unified_file_preview_edit",
                        )
                        prepared_items[0]["text"] = edited_text
                        source_summary_label = prepared_items[0]["title"]
                    else:
                        source_summary_label = f"Multi-Document Audit ({len(prepared_items)} files)"
                        with st.expander(f"Preview Extracted Content ({len(prepared_items)} documents)", expanded=False):
                            for idx, item in enumerate(prepared_items):
                                st.markdown(f"**{item['source_name']}**")
                                st.text_area(item["source_name"], value=item["text"][:1000], height=80, disabled=True, key=f"reg_prev_{idx}_{item['source_name']}")
            else:
                suite_opts = list(BATCH_REGULATION_SUITES.keys())
                if st.session_state.get("adv_suite_choice") not in suite_opts:
                    cur_s = st.session_state.get("staged_suite_choice")
                    st.session_state["adv_suite_choice"] = cur_s if cur_s in suite_opts else (suite_opts[0] if suite_opts else "")
                suite_choice = st.selectbox(
                    "Select Compliance Benchmark Suite",
                    options=suite_opts,
                    key="adv_suite_choice",
                    on_change=lambda: st.session_state.update({"staged_suite_choice": st.session_state["adv_suite_choice"]}),
                )
                prepared_items = prepare_regulatory_items("suite", suite_name=suite_choice)
                preview_text = "\n\n---\n\n".join(f"### {it['source_name']}\n{it['text']}" for it in prepared_items)
                st.text_area("Suite Clauses Preview", value=preview_text, height=180, disabled=True, key="unified_suite_preview")
                source_summary_label = suite_choice

        # STEP 02 — AUDIT CONFIGURATION
        with st.container(border=True):
            st.markdown("<span class='mi-step-badge'>STEP 02 — AUDIT CONFIGURATION</span>", unsafe_allow_html=True)
            eval_mode = "Batch / Multi-Item Audit" if len(prepared_items) > 1 else "Individual Regulation Audit"
            c_m1, c_m2, c_m3 = st.columns(3)
            c_m1.metric("Execution Mode", f"{len(prepared_items)} item(s)")
            c_m2.metric("Reasoning Model", selected_llm)
            c_m3.metric("Corpus Scope", f"All {indexed_points} chunks")
            st.caption(f"**Configuration:** `{eval_mode}` • Embedding: `{selected_embed}` ({active_embed_dim or 0}-dim)")

    with col_exec:
        # STEP 03 — ANALYSIS & EXECUTION RESULTS
        with st.container(border=True):
            st.markdown("<span class='mi-step-badge'>STEP 03 — ANALYSIS</span>", unsafe_allow_html=True)
            action_label = (
                f"◎ Initiate Batch Compliance Audit ({len(prepared_items)} items)"
                if len(prepared_items) > 1
                else "◎ Initiate Compliance Audit"
            )
            run_btn = st.button(action_label, type="primary" if can_run else "secondary", disabled=not can_run, key="btn_unified_run", width="stretch")

            if run_btn:
                if not prepared_items:
                    st.error("No valid regulatory text or readable document supplied in Step 01.")
                else:
                    try:
                        _execute_compliance_audit(
                            prepared_items=prepared_items,
                            selected_embed=selected_embed,
                            selected_llm=selected_llm,
                            ollama_url=ollama_url,
                            active_embed_dim=active_embed_dim,
                            indexed_points=indexed_points,
                            source_summary_label=source_summary_label,
                        )
                    except Exception as err:
                        st.error(f"Compliance engine error: {err}")

        _render_shared_audit_results_section("advanced")


# --- Workspace 3: ▤ Policy Library / My Policies ---

def _handle_policy_uploads(uploaded_files, rebuild_cta_label: str):
    """Shared deduplicated policy disk writer respecting 2 GB streaming & path security."""
    processed_uploads = st.session_state.setdefault("processed_policy_uploads", set())
    if not uploaded_files:
        return
    saved_count = 0
    policies_abs = os.path.abspath(POLICIES_DIR)
    for uploaded_file in uploaded_files:
        clean_name = sanitize_filename(uploaded_file.name)
        f_size = getattr(uploaded_file, "size", 0)
        upload_sig = f"{getattr(uploaded_file, 'file_id', clean_name)}:{f_size}"
        if upload_sig in processed_uploads:
            continue
        if f_size == 0:
            st.warning(f"Skipped empty file: `{clean_name}`")
            processed_uploads.add(upload_sig)
            continue
        target_path = os.path.abspath(os.path.join(POLICIES_DIR, clean_name))
        if os.path.commonpath([policies_abs, target_path]) != policies_abs:
            st.error(f"Invalid path detected: {clean_name}")
            continue
        overwriting = os.path.exists(target_path)
        tmp_path = f"{target_path}.upload_tmp"
        try:
            uploaded_file.seek(0)
            with open(tmp_path, "wb") as f:
                while chunk := uploaded_file.read(8 * 1024 * 1024):
                    f.write(chunk)
            if clean_name.lower().endswith(".pdf"):
                try:
                    extracted_chk = compliance_core._extract_pdf_pages(tmp_path).strip()
                except Exception as pdf_err:
                    extracted_chk = f"[Error reading {clean_name}: {pdf_err}]"
                if extracted_chk.startswith("[No readable text") or extracted_chk.startswith("[Error"):
                    os.remove(tmp_path)
                    st.error(f"Rejected `{clean_name}`: {extracted_chk}")
                    processed_uploads.add(upload_sig)
                    continue
            os.replace(tmp_path, target_path)
        except Exception as up_err:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            st.error(f"Upload failed for `{clean_name}`: {up_err}")
            continue
        processed_uploads.add(upload_sig)
        saved_count += 1
        if overwriting:
            st.info(f"Updated existing policy: `{clean_name}`")
    if saved_count > 0:
        st.success(f"✓ Saved {saved_count} file(s). Click **{rebuild_cta_label}** so checks include them.")


def _handle_index_rebuild(selected_embed: str, selected_llm: str, ollama_url: str, ollama_reachable: bool, embed_err: Optional[str]):
    """Shared Qdrant vector index ingestion handler."""
    if not ollama_reachable:
        st.error("AI service is unavailable. Start Ollama before updating the search index.")
    elif embed_err is not None:
        st.error(f"Search model initialization failed: {embed_err}")
    else:
        with st.spinner("Updating searchable policy library..."):
            try:
                num_chunks, indexed_names = run_ingestion(selected_embed, selected_llm, ollama_url)
                st.success(f"✓ Ready: processed {len(indexed_names)} policy documents ({num_chunks} searchable sections).")
                get_compliance_query_engine.clear()
                get_compliance_index.clear()
                check_qdrant_status.clear()
                st.rerun()
            except Exception as err:
                st.error(f"Indexing failed: {err}")


def render_beginner_policies(
    selected_embed: str,
    selected_llm: str,
    ollama_url: str,
    ollama_reachable: bool,
    embed_err: Optional[str],
    indexed_points: int,
    vector_dim: Optional[int],
    index_meta: Optional[dict],
):
    """Beginner My Policies view: upload, clear ready/pending state, search update, and safe delete."""
    ui_theme.render_page_header(
        kicker="MY POLICIES",
        title="My Organization's Policies",
        subtitle="Upload your company policies here so document checks compare regulations against your latest rules.",
        icon_name="docs",
    )

    policy_files = [f for f in sorted(os.listdir(POLICIES_DIR)) if os.path.isfile(os.path.join(POLICIES_DIR, f))]
    indexed_docs = set(index_meta.get("documents", [])) if index_meta else set()
    ready_count = sum(1 for f in policy_files if f in indexed_docs)

    ui_theme.render_kpi_strip([
        {"label": "Saved Policies", "value": len(policy_files), "desc": "Documents stored on your machine", "accent": "#4F83E8", "icon": "docs"},
        {"label": "Ready for Checks", "value": ready_count, "desc": "Searchable during compliance checks", "accent": "#10B981", "icon": "check"},
    ], columns=2)

    u_col, act_col = st.columns([1.45, 1.0], gap="large")
    with u_col:
        with st.container(border=True):
            st.markdown(f"<div class='mi-section-title'>{ui_theme.lucide_svg('upload', '#4F83E8', 15)} Upload Policy</div>", unsafe_allow_html=True)
            st.caption("Accepted files: PDF, TXT, or Markdown (.md).")
            uploaded_files = st.file_uploader(
                "Upload Policy Documents",
                type=["pdf", "txt", "md"],
                accept_multiple_files=True,
                key="beg_policy_uploader",
            )
            _handle_policy_uploads(uploaded_files, rebuild_cta_label="Update Policy Search")

    with act_col:
        with st.container(border=True):
            st.markdown(f"<div class='mi-section-title'>{ui_theme.lucide_svg('search', '#35BFCB', 15)} Update Policy Search</div>", unsafe_allow_html=True)
            st.caption("Click this after uploading or removing a file so document checks use the latest policies.")
            if st.button("⟳ Update Policy Search", type="primary", width="stretch", key="beg_btn_rebuild_index"):
                _handle_index_rebuild(selected_embed, selected_llm, ollama_url, ollama_reachable, embed_err)

    st.markdown("#### Your Saved Policies")
    if not policy_files:
        st.info("No policy documents found yet. Upload your first policy above.")
    else:
        for filename in policy_files:
            fp = os.path.join(POLICIES_DIR, filename)
            f_size_str = format_file_size(os.path.getsize(fp))
            is_indexed = filename in indexed_docs
            pill = '<span class="mi-pill mi-pill-ok">✓ Ready</span>' if is_indexed else '<span class="mi-pill mi-pill-warn">⚠ Needs Search Update</span>'
            with st.container(border=True):
                row_l, row_r = st.columns([2.8, 1.1])
                with row_l:
                    st.markdown(f"**{html.escape(filename)}** &nbsp; {pill} &nbsp; <span style='color:#94A3B8; font-size:12px;'>({f_size_str})</span>", unsafe_allow_html=True)
                with row_r:
                    with st.popover("Manage"):
                        confirm_del = st.checkbox("Confirm removal", key=f"beg_chk_del_{filename}")
                        if st.button("✕ Remove Policy", key=f"beg_btn_del_{filename}", disabled=not confirm_del, width="stretch"):
                            try:
                                os.remove(fp)
                                get_compliance_query_engine.clear()
                                get_compliance_index.clear()
                                check_qdrant_status.clear()
                                st.toast(f"Removed {filename}", icon="✅")
                                st.rerun()
                            except Exception as del_err:
                                st.error(f"Could not remove file: {del_err}")

    with st.expander("Technical Index & Text Extraction Details", expanded=False):
        st.caption(f"Indexed Sections: `{indexed_points}` • Embedding Dimensions: `{vector_dim or 384}-dim` • Model: `{selected_embed}`")
        if policy_files:
            sel_prev = st.selectbox("Inspect extracted file text", options=policy_files, key="beg_policy_prev_sel")
            st.text_area("Extracted Text", value=_get_policy_preview(os.path.join(POLICIES_DIR, sel_prev)), height=140, disabled=True, key="beg_policy_prev_box")


def render_advanced_policies(
    selected_embed: str,
    selected_llm: str,
    ollama_url: str,
    ollama_reachable: bool,
    embed_err: Optional[str],
    indexed_points: int,
    vector_dim: Optional[int],
    index_meta: Optional[dict],
):
    """Enterprise Policy Library: 2 GB ingestion, document inventory, preview, deletion & index rebuild."""
    ui_theme.render_page_header(
        kicker="▤ POLICY LIBRARY",
        title="Internal Policy Corpus & Vector Indexing",
        subtitle="Stage PDF, TXT, and Markdown policies (up to 2 GB), inspect text extractions, and manage Qdrant vectors.",
        icon_name="docs",
    )

    policy_files = [f for f in sorted(os.listdir(POLICIES_DIR)) if os.path.isfile(os.path.join(POLICIES_DIR, f))]
    indexed_docs = set(index_meta.get("documents", [])) if index_meta else set()

    ui_theme.render_kpi_strip([
        {"label": "Policy Files", "value": len(policy_files), "desc": "Documents in ./policies", "accent": "#4F83E8", "icon": "docs"},
        {"label": "Indexed Documents", "value": len(indexed_docs), "desc": "Active in vector collection", "accent": "#10B981", "icon": "check"},
        {"label": "Qdrant Vector Points", "value": indexed_points, "desc": "512-token chunks stored", "accent": "#35BFCB", "icon": "activity"},
        {"label": "Vector Dimension", "value": f"{vector_dim or 384}-dim", "desc": "Local BGE embedding space", "accent": "#94A3B8", "icon": "settings"},
    ])

    st.write("")
    u_col, act_col = st.columns([1.4, 1.0], gap="medium")
    with u_col:
        with st.container(border=True):
            st.markdown("<div class='mi-section-title'>Upload Policy Documents (.pdf, .txt, .md • Max 2 GB)</div>", unsafe_allow_html=True)
            uploaded_files = st.file_uploader(
                "Drop internal policy files here",
                type=["pdf", "txt", "md"],
                accept_multiple_files=True,
                key="policy_library_uploader",
            )
            _handle_policy_uploads(uploaded_files, rebuild_cta_label="Rebuild Vector Index")

    with act_col:
        with st.container(border=True):
            st.markdown("<div class='mi-section-title'>Vector Index Orchestration</div>", unsafe_allow_html=True)
            st.caption(f"Chunking: `512 tokens / 64 overlap` • Model: `{selected_embed}`")
            if st.button("⟳ Rebuild Vector Index", type="primary", width="stretch", key="btn_rebuild_index_lib"):
                _handle_index_rebuild(selected_embed, selected_llm, ollama_url, ollama_reachable, embed_err)

    st.markdown("#### Managed Policy Corpus")
    if not policy_files:
        st.info("No policy files found in `./policies`.")
    else:
        for filename in policy_files:
            fp = os.path.join(POLICIES_DIR, filename)
            f_size_str = format_file_size(os.path.getsize(fp))
            is_indexed = filename in indexed_docs
            pill = '<span class="mi-pill mi-pill-ok">✓ INDEXED</span>' if is_indexed else '<span class="mi-pill mi-pill-warn">⚠ STAGED</span>'
            with st.expander(f"▤ {filename} ({f_size_str})", expanded=False):
                st.markdown(f"**Index State:** {pill} &nbsp;|&nbsp; **Size:** `{f_size_str}`", unsafe_allow_html=True)
                preview_text = _get_policy_preview(fp)
                st.text_area("Extracted Policy Preview", value=preview_text, height=130, disabled=True, key=f"prev_{filename}")

                c_chk, c_del = st.columns([1.5, 1])
                with c_chk:
                    confirm_del = st.checkbox("Confirm document removal", key=f"chk_del_{filename}")
                with c_del:
                    if st.button("✕ Delete Policy", key=f"btn_del_{filename}", disabled=not confirm_del, width="stretch"):
                        try:
                            os.remove(fp)
                            get_compliance_query_engine.clear()
                            get_compliance_index.clear()
                            check_qdrant_status.clear()
                            st.toast(f"Deleted {filename}", icon="✅")
                            st.rerun()
                        except Exception as del_err:
                            st.error(f"Delete failed: {del_err}")


# --- Workspace 4: ⌘ Intelligence & Analytics / Results & Insights ---

def render_beginner_analytics():
    """Beginner Results & Insights: plain-English summary chart, priority policies, and accessible history."""
    ui_theme.render_page_header(
        kicker="RESULTS & INSIGHTS",
        title="Compliance Results & Insights",
        subtitle="See overall outcomes across your checks, where attention is needed, and inspect past results.",
        icon_name="analytics",
    )

    all_records = audit_db.get_audit_records(limit=1000)
    stats = audit_db.calculate_health_score()
    analytics = ui_theme.compute_dashboard_analytics(all_records, stats)

    col_chart, col_focus = st.columns([1.25, 1.0], gap="large")
    with col_chart:
        with st.container(border=True):
            st.markdown(f"<div class='mi-section-title'>{ui_theme.lucide_svg('analytics', '#4F83E8', 15)} How Your Checks Turned Out</div>", unsafe_allow_html=True)
            if analytics["total_audits"] == 0:
                st.info("No checks have been run yet. Run a check in **◎ Check a Document** to see insights here.")
            else:
                st.altair_chart(ui_theme.build_beginner_summary_chart(analytics), width="stretch")
                st.caption("These are the areas where more attention may be needed.")

    with col_focus:
        with st.container(border=True):
            st.markdown(f"<div class='mi-section-title'>{ui_theme.lucide_svg('alert', '#F59E0B', 15)} Policies Needing Attention</div>", unsafe_allow_html=True)
            high_risk = stats.get("high_risk_policies", [])
            if not all_records:
                st.info("Run your first check to identify any policies that need updates.")
            elif not high_risk:
                st.success("✅ No policy files currently show conflicts across your checked rules.")
            else:
                st.caption("These saved policy files had gaps in past checks:")
                for item in high_risk[:5]:
                    st.warning(f"**{item['policy']}** — flagged in {item['conflicts']} issue(s)")

    st.markdown("#### Past Checks & Downloads")
    filter_map = {
        "All Results": "ALL",
        "Issues Found": "NON_COMPLIANT",
        "Requirements Met": "COMPLIANT",
        "Needs Review": "INSUFFICIENT_EVIDENCE",
    }
    f_col1, f_col2 = st.columns([1.2, 2.2])
    with f_col1:
        friendly_filter = st.selectbox(
            "Filter checks",
            options=list(filter_map.keys()),
            key="beg_hist_filter",
        )
    with f_col2:
        search_q = st.text_input(
            "Search past checks",
            placeholder="Search by rule name or summary...",
            key="beg_hist_search",
        )

    records = audit_db.get_audit_records(
        status_filter=filter_map[friendly_filter],
        search_query=search_q,
        limit=100,
    )
    if not records:
        st.info("No past checks match your filter.")
        return

    with st.expander("Download Combined History Reports (PDF / CSV / JSON)", expanded=False):
        render_unified_export_bar(
            scope="history",
            records=records,
            report_title=f"Compliance History ({friendly_filter})",
            key_prefix="beg_hist_exp",
        )

    for rec in records[:25]:
        status = rec.get("status", "INSUFFICIENT_EVIDENCE")
        friendly_badge = _status_pill_html(status, beginner=True)
        title = html.escape(rec.get("regulation_title") or "Compliance Check")
        with st.container(border=True):
            top_l, top_r = st.columns([3.0, 1.2])
            with top_l:
                st.markdown(f"**{title}** &nbsp; {friendly_badge}", unsafe_allow_html=True)
            with top_r:
                st.caption(f"Checked: `{str(rec.get('timestamp', ''))[:16]}`")
            st.write(rec.get("reason", "No summary available."))
            if rec.get("recommended_action"):
                st.caption(f"**Suggested Action:** {rec['recommended_action']}")

            with st.expander("View Rule & Evidence Details", expanded=False):
                st.text(rec.get("regulation_text", ""))
                for idx, f in enumerate(rec.get("findings", [])):
                    f_status = _resolve_finding_status(f, status)
                    st.markdown(
                        f"- **Finding {idx + 1}** (`{html.escape(str(f.get('source_document', 'Policy')))}`) &nbsp; {_status_pill_html(f_status, beginner=True)}: {html.escape(str(f.get('discrepancy', 'N/A')))}",
                        unsafe_allow_html=True,
                    )
                    if f.get("exact_quotation") and f.get("exact_quotation") != "None":
                        st.caption(f'Quoted Policy: "{f.get("exact_quotation")}"')
                    f_act_txt = _format_finding_action_text(f_status, f.get("recommended_action"), beginner=True)
                    if f_act_txt:
                        st.caption(f"Suggested Action: {f_act_txt}")

            eligible, inelig_msg = audit_db.is_certificate_eligible(rec)
            if not eligible:
                st.button(
                    "⚠ Certificate Unavailable (Incomplete Check)",
                    disabled=True,
                    key=f"beg_dl_disabled_{rec['id']}",
                    help=inelig_msg,
                    width="stretch",
                )
            else:
                btn_lbl = "▣ Download Certificate (PDF)" if status == "COMPLIANT" else "▣ Download Issues Report (PDF)"
                try:
                    pdf_data = _get_cached_export(export_format="pdf", scope="single", audit_id=rec["id"])
                    st.download_button(
                        label=btn_lbl,
                        data=pdf_data,
                        file_name=f"compliance_certificate_audit_{rec['id']}.pdf",
                        mime="application/pdf",
                        key=f"beg_dl_pdf_{rec['id']}",
                        width="stretch",
                    )
                except Exception as err:
                    st.error(f"Could not generate PDF: {err}")


def render_advanced_analytics():
    """Enterprise Compliance Analytics, High-Risk Matrix, Evidence Quality & Searchable Audit Ledger."""
    ui_theme.render_page_header(
        kicker="⌘ INTELLIGENCE & ANALYTICS",
        title="Audit History, Risk Matrix & Evidence Analytics",
        subtitle="Inspect longitudinal compliance trends, high-conflict policy sources, evidence quality, and filterable audit logs.",
        icon_name="analytics",
    )

    all_records = audit_db.get_audit_records(limit=1000)
    stats = audit_db.calculate_health_score()
    analytics = ui_theme.compute_dashboard_analytics(all_records, stats)

    # Top Charts Grid
    ch1, ch2, ch3 = st.columns(3, gap="medium")
    with ch1:
        with st.container(border=True):
            st.markdown("<div class='mi-section-title'>⬡ Risk Distribution</div>", unsafe_allow_html=True)
            if analytics["total_audits"]:
                st.altair_chart(ui_theme.build_risk_distribution_chart(analytics["risk_counts"]), width="stretch")
            else:
                st.info("No audit records.")
    with ch2:
        with st.container(border=True):
            st.markdown("<div class='mi-section-title'>✓ Evidence Quality Breakdown</div>", unsafe_allow_html=True)
            if analytics["total_findings_analysed"]:
                st.altair_chart(ui_theme.build_evidence_quality_chart(analytics), width="stretch")
            else:
                st.info("No citations analysed yet.")
    with ch3:
        with st.container(border=True):
            st.markdown("<div class='mi-section-title'>⌘ Historical Posture Trend</div>", unsafe_allow_html=True)
            if analytics["trend_rows"]:
                st.altair_chart(ui_theme.build_trend_chart(analytics["trend_rows"]), width="stretch")
            else:
                st.info("No trend points yet.")

    # High-Risk Internal Policies Table
    with st.container(border=True):
        st.markdown("<div class='mi-section-title'>⚠ High-Risk Internal Policy Matrix</div>", unsafe_allow_html=True)
        high_risk = stats.get("high_risk_policies", [])
        if not high_risk:
            st.success("✓ No internal policy files currently flagged with compliance conflicts.")
        else:
            hr_df = pd.DataFrame([
                {"Policy Document": p["policy"], "Conflicts Flagged": p["conflicts"], "Conflict Share (%)": f"{p.get('risk_share_pct', 0)}%"}
                for p in high_risk
            ])
            st.dataframe(hr_df, width="stretch", hide_index=True)

    # Searchable Audit Ledger
    st.markdown("#### Audit History Explorer")
    f_col1, f_col2 = st.columns([1.2, 2.2])
    with f_col1:
        status_choice = st.selectbox(
            "Filter by Verdict",
            options=["ALL", "NON_COMPLIANT", "COMPLIANT", "INSUFFICIENT_EVIDENCE"],
            key="hist_filter_status",
        )
    with f_col2:
        search_query = st.text_input(
            "Search Audits",
            placeholder="Filter by regulation title, summary, or remediation...",
            key="hist_search_query",
        )

    records = audit_db.get_audit_records(status_filter=status_choice, search_query=search_query, limit=100)
    if not records:
        st.info("No audit records match the selected filters.")
        return

    st.caption(f"Showing **{len(records)}** matching record(s):")
    render_unified_export_bar(scope="history", records=records, report_title=f"Filtered Audit Report ({status_choice})", key_prefix="hist_exp")
    st.write("")

    for rec in records:
        status = rec.get("status", "INSUFFICIENT_EVIDENCE")
        risk_lbl = ui_theme.classify_record_risk(rec)
        with st.container(border=True):
            hdr_left, hdr_right = st.columns([3.2, 1])
            with hdr_left:
                st.markdown(
                    f"**Audit #{rec['id']}** &nbsp;|&nbsp; `{rec['timestamp']}` &nbsp;|&nbsp; "
                    f"{_status_pill_html(status)} &nbsp; {_risk_pill_html(risk_lbl)}",
                    unsafe_allow_html=True,
                )
                st.markdown(f"**{html.escape(rec.get('regulation_title') or 'Regulatory Check')}**")
            with hdr_right:
                st.caption(f"Model: `{rec.get('model_used', 'N/A')}`")
                st.caption(f"Latency: `{rec.get('execution_time_seconds', 0.0)}s`")

            st.write(rec.get("reason", "N/A"))
            if rec.get("recommended_action"):
                st.caption(f"Remediation: {rec.get('recommended_action')}")

            with st.expander("Inspect Evaluated Mandate & Verified Citations", expanded=False):
                st.text(rec.get("regulation_text", ""))
                for idx, f in enumerate(rec.get("findings", [])):
                    ver_tag = "✓ VERIFIED" if f.get("is_verified", True) else "⚠ UNVERIFIED"
                    f_status = _resolve_finding_status(f, status)
                    st.markdown(
                        f"- **Finding #{idx+1} ({html.escape(str(f.get('regulatory_provision', 'Provision')))})** "
                        f"`[{html.escape(str(f.get('source_document', 'Context')))}]` — `{ver_tag}` &nbsp; {_status_pill_html(f_status)}",
                        unsafe_allow_html=True,
                    )
                    if f.get("exact_quotation") and f.get("exact_quotation") != "None":
                        st.caption(f'Policy Quote: "{f.get("exact_quotation")}"')
                    st.write(f"Explanation: {f.get('discrepancy', 'N/A')}")
                    f_act_txt = _format_finding_action_text(f_status, f.get("recommended_action"), beginner=False)
                    if f_act_txt:
                        st.caption(f"Corrective Action: {f_act_txt}")

            c_pdf, c_del = st.columns([2.8, 1])
            with c_pdf:
                eligible, inelig_msg = audit_db.is_certificate_eligible(rec)
                if not eligible:
                    st.button(
                        "⚠ Certificate Unavailable (Incomplete Audit)",
                        disabled=True,
                        key=f"dl_pdf_disabled_{rec['id']}",
                        help=inelig_msg,
                        width="stretch",
                    )
                else:
                    btn_lbl = "▣ Download PDF Certificate" if status == "COMPLIANT" else "▣ Download Discrepancy Report (PDF)"
                    try:
                        single_pdf = _get_cached_export(export_format="pdf", scope="single", audit_id=rec["id"])
                        st.download_button(
                            label=btn_lbl,
                            data=single_pdf,
                            file_name=f"compliance_certificate_audit_{rec['id']}.pdf",
                            mime="application/pdf",
                            key=f"dl_pdf_single_{rec['id']}",
                            width="stretch",
                        )
                    except Exception as err:
                        st.error(f"PDF export failed for Audit #{rec['id']}: {err}")
            with c_del:
                if st.button("✕ Delete", key=f"del_rec_{rec['id']}", width="stretch"):
                    audit_db.delete_audit_record(rec["id"])
                    st.toast(f"Deleted Audit #{rec['id']}", icon="✅")
                    st.rerun()

    with st.expander("⚙ Database Maintenance (Purge History)", expanded=False):
        st.warning("This permanently removes all saved records from `audit_history.db`.")
        confirm_purge = st.checkbox("I confirm wiping all saved audit history.", key="confirm_purge_audits")
        if st.button("Purge All Records", type="secondary", disabled=not confirm_purge):
            count = audit_db.clear_all_audits()
            st.success(f"Purged {count} record(s).")
            st.rerun()


# --- Workspace 5: ⇄ Regulatory Drift / Policy Changes ---

def _latest_benchmark_audit(all_records: List[Dict[str, Any]], info: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return latest persisted audit matching a tracked regulatory benchmark."""
    bid_tokens = info["benchmark_id"].replace("_", " ").split()[:2]
    full_title = info["title"].lower()
    for r in all_records:
        title_l = (r.get("regulation_title") or "").lower()
        if full_title in title_l or all(tok in title_l for tok in bid_tokens):
            return r
    return None


def render_beginner_drift(
    selected_embed: str,
    selected_llm: str,
    ollama_url: str,
    active_embed_dim: Optional[int],
    indexed_points: int,
    can_run: bool,
):
    """Beginner Policy Changes workspace: clear view of tracked regulatory benchmarks & real check statuses."""
    ui_theme.render_page_header(
        kicker="POLICY CHANGES",
        title="Track Important Rule & Policy Updates",
        subtitle="See how your current policies match against major regulatory updates without guessing.",
        icon_name="drift",
    )

    all_records = audit_db.get_audit_records(limit=500)

    st.markdown("#### Key Regulatory Updates Monitored")
    cols = st.columns(len(DRIFT_PRESETS))
    for col, (_label, info) in zip(cols, DRIFT_PRESETS.items()):
        latest = _latest_benchmark_audit(all_records, info)
        if not latest:
            attn_pill = '<span class="mi-pill mi-pill-info">◎ Not Checked Yet</span>'
        elif latest["status"] == "NON_COMPLIANT":
            attn_pill = '<span class="mi-pill mi-pill-fail">✕ Attention Needed</span>'
        elif latest["status"] == "COMPLIANT":
            attn_pill = '<span class="mi-pill mi-pill-ok">✓ Up to Date</span>'
        else:
            attn_pill = '<span class="mi-pill mi-pill-warn">⚠ Needs Review</span>'

        with col:
            with st.container(border=True):
                st.markdown(attn_pill, unsafe_allow_html=True)
                st.markdown(f"**{html.escape(info['title'])}**")
                st.write(info["description"])
                if latest:
                    st.caption(f"Latest result ({str(latest['timestamp'])[:16]}): {(latest.get('reason') or '')[:130]}")
                else:
                    st.caption("No check run on this update yet.")

    st.write("")
    all_opt = "⇄ Check All Updates Together"
    custom_opt = "✍️ Check a Different Rule Update..."
    choice = st.selectbox(
        "Choose a rule update to check against your policies",
        options=[all_opt] + list(DRIFT_PRESETS.keys()) + [custom_opt],
        key="beg_drift_choice",
    )

    if choice == all_opt:
        if st.button("⇄ Check All Updates", type="primary" if can_run else "secondary", disabled=not can_run, key="btn_beg_drift_all", width="stretch"):
            try:
                _execute_drift_sweep(selected_embed, selected_llm, ollama_url, active_embed_dim, indexed_points)
            except Exception as err:
                st.error(f"Could not complete update check: {err}")

        persisted_sweep = st.session_state.get("last_drift_sweep_view")
        if persisted_sweep:
            sweep_res = persisted_sweep["sweep_res"]
            gaps = sweep_res["non_compliant_count"]
            if gaps > 0:
                st.error(f"⚠️ **Attention Needed:** {gaps} of {sweep_res['total_count']} updates conflict with your saved policies.")
            else:
                st.success("✅ **Up to Date:** Your saved policies meet all checked regulatory updates.")
            render_unified_export_bar(
                scope="batch",
                audit_ids=sweep_res["audit_ids"],
                report_title="Policy Changes Summary Report",
                key_prefix=f"beg_drift_sweep_exp_{'_'.join(map(str, sweep_res['audit_ids']))}",
            )
            for r in sweep_res["results"]:
                friendly = "Requirements Met" if r["status"] == "COMPLIANT" else ("Attention Needed" if r["status"] == "NON_COMPLIANT" else "Needs Review")
                with st.expander(f"{r['regulation_title']} — {friendly}", expanded=(r["status"] == "NON_COMPLIANT")):
                    render_beginner_compliance_results(
                        structured_res=r["structured_res"],
                        verified_findings=r["verified_findings"],
                        retrieved_nodes=r.get("retrieved_nodes"),
                        retrieval_stats=r.get("retrieval_stats"),
                        evidence_summary=r["evidence_summary"],
                        audit_id=r["audit_id"],
                    )
    else:
        d_title = DRIFT_PRESETS[choice]["title"] if choice in DRIFT_PRESETS else "Custom Rule Update"
        default_txt = DRIFT_PRESETS[choice]["text"] if choice in DRIFT_PRESETS else ""
        eval_text = st.text_area("Rule update text", value=default_txt, height=160, key="beg_drift_text")

        if st.button("⇄ Check This Update", type="primary" if can_run else "secondary", disabled=not can_run, key="btn_beg_drift_one", width="stretch"):
            if not eval_text.strip():
                st.error("Please paste rule text to check.")
            else:
                try:
                    _execute_single_drift(eval_text, d_title, selected_embed, selected_llm, ollama_url, active_embed_dim, indexed_points)
                except Exception as err:
                    st.error(f"Check failed: {err}")

        persisted_drift = st.session_state.get("last_drift_single_view")
        if persisted_drift:
            res = persisted_drift["res"]
            render_beginner_compliance_results(
                structured_res=res["structured_res"],
                verified_findings=res["verified_findings"],
                retrieved_nodes=res.get("retrieved_nodes"),
                retrieval_stats=res.get("retrieval_stats"),
                evidence_summary=res["evidence_summary"],
                audit_id=res["audit_id"],
            )
            if res.get("audit_id"):
                render_unified_export_bar(scope="single", audit_id=res["audit_id"], key_prefix=f"beg_drift_exp_{res['audit_id']}")


def render_advanced_drift(
    selected_embed: str,
    selected_llm: str,
    ollama_url: str,
    active_embed_dim: Optional[int],
    indexed_points: int,
    can_run: bool,
):
    """Enterprise Regulatory Monitoring Console for emerging statutory drift analysis."""
    ui_theme.render_page_header(
        kicker="⇄ REGULATORY DRIFT MONITOR",
        title="Regulatory Change & Policy Drift Console",
        subtitle="Track emerging regulatory benchmarks, execute full drift sweeps, and inspect historical drift impacts.",
        icon_name="drift",
    )

    all_records = audit_db.get_audit_records(limit=500)

    # Benchmark Cards showing real observed status from audit_history.db
    st.markdown("#### Active Regulatory Benchmarks")
    b_cols = st.columns(len(DRIFT_PRESETS))
    for col, (_label, info) in zip(b_cols, DRIFT_PRESETS.items()):
        latest = _latest_benchmark_audit(all_records, info)
        drift_badge = _status_pill_html(latest["status"]) if latest else '<span class="mi-pill mi-pill-cyan">◎ UNTESTED</span>'
        with col:
            with st.container(border=True):
                st.markdown(f"{_risk_pill_html(info['severity'])} &nbsp; {drift_badge}", unsafe_allow_html=True)
                st.markdown(f"**{html.escape(info['title'])}**")
                st.caption(f"{info['category']} • {info['effective_horizon']}")
                st.write(info["description"])
                if latest:
                    st.caption(f"Last Checked: `{latest['timestamp']}` (Audit #{latest['id']})")

    st.write("")
    full_scan_option = "⇄ Scan All Regulatory Benchmarks (Full Drift Sweep)"
    custom_option = "✍️ Custom Statutory Update..."
    preset_choice = st.selectbox(
        "Drift Evaluation Target",
        options=[full_scan_option] + list(DRIFT_PRESETS.keys()) + [custom_option],
        key="drift_preset_choice",
    )

    if preset_choice == full_scan_option:
        if st.button("⇄ Initiate Full Regulatory Drift Sweep", type="primary" if can_run else "secondary", disabled=not can_run, key="btn_run_full_drift", width="stretch"):
            try:
                _execute_drift_sweep(selected_embed, selected_llm, ollama_url, active_embed_dim, indexed_points)
            except Exception as err:
                st.error(f"Drift sweep failed: {err}")

        persisted_sweep = st.session_state.get("last_drift_sweep_view")
        if persisted_sweep:
            sweep_res = persisted_sweep["sweep_res"]
            drifts = sweep_res["non_compliant_count"]
            if drifts > 0:
                st.error(f"✕ CRITICAL POLICY DRIFT: {drifts} of {sweep_res['total_count']} benchmarks conflict with indexed policies.")
            else:
                st.success("✓ ZERO POLICY DRIFT: Internal policies conform across all screened benchmarks.")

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
    else:
        d_title = DRIFT_PRESETS[preset_choice]["title"] if preset_choice in DRIFT_PRESETS else "Custom Statutory Update"
        default_eval_text = DRIFT_PRESETS[preset_choice]["text"] if preset_choice in DRIFT_PRESETS else ""
        eval_text = st.text_area("Statutory Benchmark Text", value=default_eval_text, height=175, key="drift_eval_box")

        if st.button("⇄ Evaluate Drift Impact", type="primary" if can_run else "secondary", disabled=not can_run, key="btn_run_drift", width="stretch"):
            if not eval_text.strip():
                st.error("Please enter regulatory text to evaluate.")
            else:
                try:
                    _execute_single_drift(eval_text, d_title, selected_embed, selected_llm, ollama_url, active_embed_dim, indexed_points)
                except Exception as err:
                    st.error(f"Drift analysis failed: {err}")

        persisted_drift = st.session_state.get("last_drift_single_view")
        if persisted_drift:
            res = persisted_drift["res"]
            render_compliance_report(
                structured_res=res["structured_res"],
                verified_findings=res["verified_findings"],
                selected_llm=persisted_drift["selected_llm"],
                selected_embed=persisted_drift["selected_embed"],
                active_embed_dim=persisted_drift["active_embed_dim"],
                evidence_summary=res["evidence_summary"],
                audit_id=res["audit_id"],
            )
            render_policy_citations_panel(
                retrieved_nodes=res["retrieved_nodes"],
                retrieval_stats=res["retrieval_stats"],
                timings=res["timings"],
                selected_llm=persisted_drift["selected_llm"],
            )
            if res.get("audit_id"):
                render_unified_export_bar(scope="single", audit_id=res["audit_id"], key_prefix=f"drift_exp_{res['audit_id']}")

    # Historical Drift Records Table
    drift_hist = [
        r for r in all_records
        if re.search(r"\b(drift|digital privacy|eu ai|nist csf)\b", (r.get("regulation_title") or "").lower())
    ]
    if drift_hist:
        with st.expander(f"Historical Drift Evaluations ({len(drift_hist)} records)", expanded=False):
            st.dataframe(
                pd.DataFrame([
                    {"Audit ID": r["id"], "Timestamp": r["timestamp"], "Benchmark": r.get("regulation_title"), "Status": r["status"], "Risk": ui_theme.classify_record_risk(r)}
                    for r in drift_hist[:20]
                ]),
                width="stretch",
                hide_index=True,
            )


# --- Workspace 6: ▣ Reports & Certificates / Reports ---

def render_beginner_reports():
    """Beginner Reports workspace: Download Report, Download Certificate (when eligible), View Previous Reports."""
    ui_theme.render_page_header(
        kicker="REPORTS",
        title="Reports & Certificates",
        subtitle="Download easy-to-read compliance reports and certificates from your completed checks.",
        icon_name="report",
    )

    all_records = audit_db.get_audit_records(limit=500)
    if not all_records:
        st.info("No reports are ready yet. Run a check in **◎ Check a Document** first.")
        st.button("◎ Go to Check a Document", type="primary", on_click=_navigate_to, args=("audit",), key="beg_rep_empty_cta")
        return

    c_main, c_dl = st.columns([1.55, 1.0], gap="large")
    rec = None
    with c_main:
        with st.container(border=True):
            st.markdown(f"<div class='mi-section-title'>{ui_theme.lucide_svg('report', '#4F83E8', 15)} Select a Check to Download</div>", unsafe_allow_html=True)
            ui_theme.render_callout_notice(
                "Compliance Certificates are issued only when all rules are met. Checks with gaps create a Discrepancy Report; incomplete checks cannot receive a certificate.",
                accent="#4F83E8",
                icon_name="info",
            )
            sel_id = st.selectbox(
                "Choose a past check",
                options=[r["id"] for r in all_records],
                format_func=lambda aid: next(
                    (
                        f"{x.get('regulation_title', 'Check')[:58]} — "
                        + ("Requirements Met" if x["status"] == "COMPLIANT" else ("Issues Found" if x["status"] == "NON_COMPLIANT" else "Needs Review"))
                        for x in all_records if x["id"] == aid
                    ),
                    str(aid),
                ),
                key="beg_rep_select",
            )
            rec = audit_db.get_audit_by_id(sel_id)
            if rec:
                friendly = "Requirements Met" if rec["status"] == "COMPLIANT" else ("Issues Found" if rec["status"] == "NON_COMPLIANT" else "Needs Review")
                st.markdown(f"**Outcome:** {friendly} · **Checked:** `{str(rec.get('timestamp', ''))[:16]}`")
                st.write(rec.get("reason") or "No summary recorded.")
                if rec.get("recommended_action"):
                    st.caption(f"Suggested Action: {rec['recommended_action']}")

    with c_dl:
        if rec:
            eligible, msg = audit_db.is_certificate_eligible(rec)
            if rec["status"] == "COMPLIANT" and eligible:
                title_txt = "Download Certificate & Report"
                desc_txt = "Includes the official Compliance Certificate confirming all checked requirements were met, plus structured data exports."
            elif rec["status"] == "NON_COMPLIANT" and eligible:
                title_txt = "Download Issues Report"
                desc_txt = "Generates a PDF report explaining each gap found and recommended next steps."
            else:
                title_txt = "Certificate Unavailable"
                desc_txt = msg
            render_report_action_panel(
                scope="single",
                audit_id=rec["id"],
                key_prefix=f"beg_rep_single_{rec['id']}",
                panel_title=title_txt,
                panel_desc=desc_txt,
            )

    with st.container(border=True):
        st.markdown(f"<div class='mi-section-title'>{ui_theme.lucide_svg('docs', '#35BFCB', 15)} View Previous Reports & Combined Exports</div>", unsafe_allow_html=True)
        st.caption("Download a combined PDF, CSV, or JSON package covering all past checks.")
        render_unified_export_bar(
            scope="history",
            records=all_records,
            report_title="Complete Compliance Summary Report",
            key_prefix="beg_rep_all_hist",
        )
        st.write("")
        st.dataframe(
            pd.DataFrame([
                {
                    "Rule Checked": (r.get("regulation_title") or "Check")[:62],
                    "Outcome": "Requirements Met" if r["status"] == "COMPLIANT" else ("Issues Found" if r["status"] == "NON_COMPLIANT" else "Needs Review"),
                    "Date": str(r.get("timestamp", ""))[:16],
                }
                for r in all_records[:20]
            ]),
            width="stretch",
            hide_index=True,
        )


def render_advanced_reports():
    """Unified Reporting & Certificates Center backed directly by audit_db.generate_report."""
    ui_theme.render_page_header(
        kicker="▣ REPORTS & CERTIFICATES",
        title="Compliance Certificates & Governance Exports",
        subtitle="Generate verified PDF compliance certificates, discrepancy reports, batch summaries, and structured datasets.",
        icon_name="report",
    )

    all_records = audit_db.get_audit_records(limit=500)
    if not all_records:
        st.info("No audit records exist yet. Run an evaluation in **◎ Compliance Audit** first.")
        return

    tab_ind, tab_batch, tab_hist = st.tabs([
        "▣ Individual Certificates & Reports",
        "▤ Batch & Multi-Audit Exports",
        "⌘ Historical Governance Archive",
    ])

    with tab_ind:
        ui_theme.render_callout_notice(
            "Official Compliance Certificates are issued strictly for COMPLIANT audits. NON_COMPLIANT records produce Discrepancy Reports; incomplete or failed audits cannot receive certificates.",
            accent="#3B82F6",
            icon_name="info",
        )

        col_preview, col_actions = st.columns([1.65, 1.0], gap="large")
        with col_preview:
            sel_id = st.selectbox(
                "Select Audit Record",
                options=[r["id"] for r in all_records],
                format_func=lambda aid: next(
                    (f"Audit #{x['id']} • {x.get('regulation_title', 'Audit')[:62]} ({x['status']})" for x in all_records if x["id"] == aid),
                    str(aid),
                ),
                key="rep_single_select",
            )
            rec = audit_db.get_audit_by_id(sel_id)
            if rec:
                risk_lbl = ui_theme.classify_record_risk(rec)
                findings = rec.get("findings") or []
                ver_c = sum(1 for f in findings if f.get("is_verified", True))
                sources_lbl = ", ".join(rec.get("policy_sources") or []) or "All Indexed Policies"

                with st.container(border=True):
                    ui_theme.render_html(
                        f"""
                        <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
                            <span style="font-size:12px; font-weight:700; color:#94A3B8; letter-spacing:0.06em;">AUDIT RECORD #{rec['id']}</span>
                            <div style="display:flex; gap:6px; align-items:center;">
                                {_status_pill_html(rec['status'])}
                                {_risk_pill_html(risk_lbl)}
                            </div>
                        </div>
                        <div style="font-size:16px; font-weight:600; color:#E8EEF7; line-height:1.35; margin-bottom:8px;">
                            {html.escape(rec.get('regulation_title') or 'Compliance Evaluation')}
                        </div>
                        <div class="mi-meta-grid">
                            <div>
                                <div class="mi-meta-item-lbl">Audit Timestamp</div>
                                <div class="mi-meta-item-val">{html.escape(str(rec.get('timestamp', 'N/A')))}</div>
                            </div>
                            <div>
                                <div class="mi-meta-item-lbl">Inference Model</div>
                                <div class="mi-meta-item-val">{html.escape(str(rec.get('model_used', 'N/A')))}</div>
                            </div>
                            <div>
                                <div class="mi-meta-item-lbl">Citations Verified</div>
                                <div class="mi-meta-item-val">{ver_c} / {len(findings)} finding(s)</div>
                            </div>
                            <div>
                                <div class="mi-meta-item-lbl">Policy Scope</div>
                                <div class="mi-meta-item-val">{html.escape(sources_lbl[:55])}</div>
                            </div>
                        </div>
                        <div style="font-size:11px; font-weight:600; text-transform:uppercase; letter-spacing:0.05em; color:#64748B; margin-bottom:4px;">Executive Summary</div>
                        <div style="font-size:13px; color:#CBD5E1; line-height:1.55;">
                            {html.escape(rec.get('reason') or 'No summary available.')}
                        </div>
                        """
                    )
                    if rec.get("recommended_action"):
                        st.markdown("<hr class='mi-divider'>", unsafe_allow_html=True)
                        st.caption(f"**Recommended Action:** {rec.get('recommended_action')}")

        with col_actions:
            if rec:
                eligible, msg = audit_db.is_certificate_eligible(rec)
                if rec["status"] == "COMPLIANT" and eligible:
                    doc_desc = "Issues a signed-layout Official Statutory Compliance Certificate confirming policy alignment."
                elif rec["status"] == "NON_COMPLIANT" and eligible:
                    doc_desc = "Generates a formal Statutory Non-Compliance Discrepancy Report detailing conflicting clauses."
                else:
                    doc_desc = msg
                render_report_action_panel(
                    scope="single",
                    audit_id=rec["id"],
                    key_prefix=f"rep_center_single_{rec['id']}",
                    panel_title="Certificate & Export Actions",
                    panel_desc=doc_desc,
                )

    with tab_batch:
        col_b_left, col_b_right = st.columns([1.6, 1.0], gap="large")
        with col_b_left:
            default_ids = [r["id"] for r in all_records[:min(3, len(all_records))]]
            selected_ids = st.multiselect(
                "Select Audit IDs for Consolidated Batch Report",
                options=[r["id"] for r in all_records],
                default=default_ids,
                format_func=lambda aid: next((f"#{x['id']} — {x.get('regulation_title', 'Audit')[:54]}" for x in all_records if x["id"] == aid), str(aid)),
                key="rep_batch_ids",
            )
            custom_title = st.text_input("Batch Report Title", value="Consolidated Multi-Audit Compliance Report", key="rep_batch_title")
            if selected_ids:
                batch_preview = audit_db.get_audit_records_by_ids(selected_ids)
                st.dataframe(
                    pd.DataFrame([
                        {"Audit ID": r["id"], "Regulation": (r.get("regulation_title") or "")[:55], "Status": r["status"], "Date": r["timestamp"]}
                        for r in batch_preview
                    ]),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("Select one or more Audit IDs to preview and export.")

        with col_b_right:
            if selected_ids:
                render_report_action_panel(
                    scope="batch",
                    audit_ids=selected_ids,
                    report_title=custom_title,
                    key_prefix=f"rep_center_batch_{'_'.join(map(str, selected_ids[:4]))}",
                    panel_title="Batch Report Exports",
                    panel_desc=f"Compiles {len(selected_ids)} selected audit evaluation(s) with aggregate posture KPIs.",
                )

    with tab_hist:
        col_h_left, col_h_right = st.columns([1.6, 1.0], gap="large")
        with col_h_left:
            status_filter = st.selectbox(
                "Filter Historical Records by Verdict",
                options=["ALL", "COMPLIANT", "NON_COMPLIANT", "INSUFFICIENT_EVIDENCE"],
                key="rep_hist_filter",
            )
            filtered = audit_db.get_audit_records(status_filter=status_filter, limit=500)
            if filtered:
                m1, m2, m3 = st.columns(3)
                m1.metric("Matched Records", len(filtered))
                m2.metric("Compliant", sum(1 for r in filtered if r["status"] == "COMPLIANT"))
                m3.metric("Non-Compliant", sum(1 for r in filtered if r["status"] == "NON_COMPLIANT"))
                st.dataframe(
                    pd.DataFrame([
                        {"Audit ID": r["id"], "Regulation": (r.get("regulation_title") or "")[:55], "Status": r["status"], "Date": r["timestamp"]}
                        for r in filtered[:15]
                    ]),
                    width="stretch",
                    hide_index=True,
                )
            else:
                st.info("No historical records match this status filter.")

        with col_h_right:
            if filtered:
                render_report_action_panel(
                    scope="history",
                    records=filtered,
                    report_title=f"Historical Compliance Governance Report ({status_filter})",
                    key_prefix=f"rep_center_hist_{status_filter}",
                    panel_title="Governance Archive Exports",
                    panel_desc=f"Exports all {len(filtered)} matching records with executive health score and high-risk policy matrix.",
                )


# --- Workspace 7: ⚙ System Health / System Status ---

def _probe_sqlite_health() -> tuple[str, Optional[str], str, int]:
    """Shared real-time SQLite database probe used across Beginner & Advanced health views."""
    sqlite_status = "Connected"
    sqlite_err = None
    last_audit_info = "Not Tested"
    total_db_records = 0
    try:
        db_records = audit_db.get_audit_records(limit=50)
        total_db_records = len(db_records)
        if db_records:
            last_rec = db_records[0]
            last_audit_info = f"#{last_rec['id']} • {last_rec['timestamp']} ({last_rec['status']})"
    except Exception as err:
        sqlite_status = "Unavailable"
        sqlite_err = str(err)
    return sqlite_status, sqlite_err, last_audit_info, total_db_records


def render_beginner_health(
    ollama_url: str,
    ollama_reachable: bool,
    available_models: List[str],
    selected_llm: str,
    model_available: bool,
    selected_embed: str,
    active_embed_dim: Optional[int],
    embed_err: Optional[str],
    indexed_points: int,
    vector_dim: Optional[int],
    is_index_compatible: bool,
    compat_msg: str,
):
    """Beginner System Status: plain-English cards for AI Service, Document Search, Database, Policy Availability."""
    h_left, h_right = st.columns([4, 1.2])
    with h_left:
        ui_theme.render_page_header(
            kicker="SYSTEM STATUS",
            title="Is Everything Ready?",
            subtitle="Quick check of your local AI service, policy search, database, and uploaded policy files.",
            icon_name="settings",
        )
    with h_right:
        st.write("")
        if st.button("⟳ Check Again", type="secondary", key="beg_btn_refresh_health", width="stretch"):
            check_ollama_status.clear()
            check_qdrant_status.clear()
            st.rerun()

    policy_files = [f for f in sorted(os.listdir(POLICIES_DIR)) if os.path.isfile(os.path.join(POLICIES_DIR, f))]
    sqlite_status, sqlite_err, last_audit_info, total_db_records = _probe_sqlite_health()

    if ollama_reachable and model_available:
        ai_state, ai_tone, ai_desc = "Connected", "ok", "Your local AI service is running and ready to analyze documents."
    elif ollama_reachable:
        ai_state, ai_tone, ai_desc = "Unavailable", "warn", f"AI service is running, but the configured model ({selected_llm}) is missing."
    else:
        ai_state, ai_tone, ai_desc = "Disconnected", "fail", "Local AI service is not reachable yet. Start Ollama to run checks."

    if embed_err is not None or (indexed_points > 0 and not is_index_compatible):
        search_state, search_tone, search_desc = "Unavailable", "fail", "Document search needs repair or a search index refresh in My Policies."
    elif indexed_points > 0:
        search_state, search_tone, search_desc = "Available", "ok", f"Search is active across {indexed_points} indexed policy sections."
    else:
        search_state, search_tone, search_desc = "Not Tested", "warn", "No policies have been prepared for search yet. Update search in My Policies."

    if sqlite_err is None:
        db_state, db_tone, db_desc = "Connected", "ok", f"History database is healthy ({total_db_records} saved check record(s))."
    else:
        db_state, db_tone, db_desc = "Unavailable", "fail", "Could not connect to the local history database."

    if not policy_files:
        pol_state, pol_tone, pol_desc = "Unavailable", "warn", "No policy files found yet. Add policy files in My Policies."
    elif indexed_points > 0 and is_index_compatible:
        pol_state, pol_tone, pol_desc = "Available", "ok", f"{len(policy_files)} policy file(s) are loaded and ready to check."
    else:
        pol_state, pol_tone, pol_desc = "Not Tested", "warn", f"{len(policy_files)} policy file(s) uploaded; click Update Policy Search in My Policies."

    ui_theme.render_beginner_status_cards([
        {"title": "AI Service", "state": ai_state, "tone": ai_tone, "description": ai_desc, "icon": "cpu"},
        {"title": "Document Search", "state": search_state, "tone": search_tone, "description": search_desc, "icon": "search"},
        {"title": "Database", "state": db_state, "tone": db_tone, "description": db_desc, "icon": "database"},
        {"title": "Policy Availability", "state": pol_state, "tone": pol_tone, "description": pol_desc, "icon": "docs"},
    ])

    with st.expander("Detailed Technical Diagnostics", expanded=False):
        st.caption(
            f"Ollama URL: `{ollama_url}` | Model: `{selected_llm}` | Embedding: `{selected_embed}` ({active_embed_dim or 0}-dim) | "
            f"Qdrant Points: `{indexed_points}` ({vector_dim or 0}-dim) | SQLite: `{sqlite_status}` | Last Check: {last_audit_info}"
        )
        st.caption(compat_msg)
        if available_models:
            st.caption(f"Installed Ollama Models: {', '.join(available_models)}")


def render_advanced_health(
    ollama_url: str,
    ollama_reachable: bool,
    available_models: List[str],
    selected_llm: str,
    model_available: bool,
    selected_embed: str,
    active_embed_dim: Optional[int],
    embed_err: Optional[str],
    indexed_points: int,
    vector_dim: Optional[int],
    is_index_compatible: bool,
    compat_msg: str,
):
    """Real-time System Health & Diagnostics screen with explicit live status states."""
    h_left, h_right = st.columns([4, 1.1])
    with h_left:
        ui_theme.render_page_header(
            kicker="⚙ SYSTEM HEALTH",
            title="Local AI & Storage Infrastructure Diagnostics",
            subtitle="Real-time telemetry across Ollama inference, HuggingFace embeddings, Qdrant vectors, and SQLite persistence.",
            icon_name="settings",
        )
    with h_right:
        st.write("")
        if st.button("⟳ Refresh Telemetry", type="secondary", key="btn_refresh_health", width="stretch"):
            check_ollama_status.clear()
            check_qdrant_status.clear()
            st.rerun()

    policy_files = [f for f in sorted(os.listdir(POLICIES_DIR)) if os.path.isfile(os.path.join(POLICIES_DIR, f))]
    sqlite_status, sqlite_err, last_audit_info, total_db_records = _probe_sqlite_health()

    r1_c1, r1_c2, r1_c3 = st.columns(3, gap="medium")
    with r1_c1:
        with st.container(border=True):
            pill = '<span class="mi-pill mi-pill-ok">✓ Connected</span>' if ollama_reachable else '<span class="mi-pill mi-pill-fail">✕ Disconnected</span>'
            st.markdown(f"**Ollama Runtime** &nbsp; {pill}", unsafe_allow_html=True)
            st.caption(f"Endpoint: `{ollama_url}`")
            st.caption(f"Installed Models: {', '.join(available_models) if available_models else 'None detected'}")
    with r1_c2:
        with st.container(border=True):
            pill = '<span class="mi-pill mi-pill-ok">✓ Available</span>' if model_available else ('<span class="mi-pill mi-pill-warn">⚠ Unavailable</span>' if ollama_reachable else '<span class="mi-pill mi-pill-fail">✕ Disconnected</span>')
            st.markdown(f"**Primary LLM Model** &nbsp; {pill}", unsafe_allow_html=True)
            st.caption(f"Configured: `{selected_llm}`")
            st.caption(f"Max Predict: `{OLLAMA_MAX_TOKENS}` tokens • Keep-Alive: `{OLLAMA_KEEP_ALIVE}`")
    with r1_c3:
        with st.container(border=True):
            pill = '<span class="mi-pill mi-pill-ok">✓ Connected</span>' if (embed_err is None and active_embed_dim) else '<span class="mi-pill mi-pill-fail">✕ Unavailable</span>'
            st.markdown(f"**Embedding Engine** &nbsp; {pill}", unsafe_allow_html=True)
            st.caption(f"Model: `{selected_embed}`")
            st.caption(f"Vector Dimension: `{active_embed_dim or 'N/A'}-dim`" + (f" • Error: {embed_err}" if embed_err else ""))

    r2_c1, r2_c2, r2_c3 = st.columns(3, gap="medium")
    with r2_c1:
        with st.container(border=True):
            if indexed_points > 0 and is_index_compatible:
                q_pill = '<span class="mi-pill mi-pill-ok">✓ Connected</span>'
            elif indexed_points > 0:
                q_pill = '<span class="mi-pill mi-pill-warn">⚠ Incompatible</span>'
            else:
                q_pill = '<span class="mi-pill mi-pill-warn">◎ Untested / Empty</span>'
            st.markdown(f"**Qdrant Vector DB** &nbsp; {q_pill}", unsafe_allow_html=True)
            st.caption(f"Points: `{indexed_points}` • Dim: `{vector_dim or 0}-dim`")
            st.caption(compat_msg)
    with r2_c2:
        with st.container(border=True):
            s_pill = f'<span class="mi-pill mi-pill-ok">✓ {sqlite_status}</span>' if sqlite_err is None else '<span class="mi-pill mi-pill-fail">✕ Unavailable</span>'
            st.markdown(f"**SQLite Audit DB** &nbsp; {s_pill}", unsafe_allow_html=True)
            st.caption(f"Records: `{total_db_records}` • Path: `audit_history.db`")
            st.caption(f"Last Audit: {last_audit_info}")
    with r2_c3:
        with st.container(border=True):
            p_pill = '<span class="mi-pill mi-pill-ok">✓ Loaded</span>' if policy_files else '<span class="mi-pill mi-pill-warn">⚠ Empty</span>'
            st.markdown(f"**Ingested Policies** &nbsp; {p_pill}", unsafe_allow_html=True)
            st.caption(f"Policy Files in Corpus: `{len(policy_files)}`")
            st.caption(", ".join(policy_files[:4]) if policy_files else "None")


# Backward-compatible aliases preserving external references
render_overview_view = render_advanced_overview
render_compliance_audit_view = render_advanced_audit
render_policy_library_view = render_advanced_policies
render_analytics_view = render_advanced_analytics
render_drift_view = render_advanced_drift
render_reports_view = render_advanced_reports
render_system_health_view = render_advanced_health


# --- Main Dual-Mode Entrypoint & Dispatcher ---

def _on_mode_change():
    """Persist mode toggle cleanly without altering audit state, index, or Ollama."""
    chosen = st.session_state.get("sidebar_mode_radio", "beginner")
    if chosen in VALID_INTERFACE_MODES and chosen != st.session_state.get("interface_mode"):
        st.session_state["interface_mode"] = chosen
        save_ui_mode_preference(chosen)


def _on_workspace_change():
    """Keep canonical active_workspace synchronized across workspace & mode transitions."""
    chosen_ws = st.session_state.get("sidebar_nav_radio", "overview")
    if chosen_ws in WORKSPACE_KEYS:
        st.session_state["active_workspace"] = chosen_ws


def main():
    initialize_directories()
    init_interface_state()
    interface_mode = st.session_state["interface_mode"]
    ui_theme.inject_midnight_theme(interface_mode=interface_mode)

    nav_labels = BEGINNER_NAV_LABELS if interface_mode == "beginner" else ADVANCED_NAV_LABELS
    if st.session_state.get("sidebar_mode_radio") != interface_mode:
        st.session_state["sidebar_mode_radio"] = interface_mode
    if st.session_state.get("sidebar_nav_radio") != st.session_state["active_workspace"]:
        st.session_state["sidebar_nav_radio"] = st.session_state["active_workspace"]

    ollama_url = st.session_state.get("cfg_ollama_url", OLLAMA_BASE_URL)
    selected_embed = st.session_state.get("cfg_embed_model", DEFAULT_EMBEDDING_MODEL)

    # Sidebar: Branding + Dual-Mode Toggle + 7-Workspace Navigation + System Status & Engine Config
    with st.sidebar:
        if interface_mode == "beginner":
            ui_theme.render_html(
                f"""
                <div class="grc-brand-wrap">
                    <div class="grc-brand-left">
                        <div class="grc-brand-icon">{ui_theme.lucide_svg("shield", "#4F83E8", 15)}</div>
                        <div>
                            <p class="grc-brand-name">AI COMPLIANCE</p>
                            <p class="grc-brand-sub">Governance &amp; Policy Monitor</p>
                        </div>
                    </div>
                    <span class="grc-ver-chip">v2.5</span>
                </div>
                <div class="grc-nav-section">Interface Mode</div>
                """
            )
        else:
            ui_theme.render_html(
                f"""
                <div class="adv-brand-box">
                    <div class="adv-brand-top">
                        <div class="adv-brand-shield">{ui_theme.lucide_svg("shield", "#FFFFFF", 18)}</div>
                        <div>
                            <p class="adv-brand-title">AI Compliance Intelligence</p>
                            <p class="adv-brand-sub">Governance &amp; Policy Monitoring Platform</p>
                        </div>
                    </div>
                    <div class="adv-status-pill">
                        <span class="grc-dot" style="background:#10B981;"></span>
                        <span>v2.5</span>
                        <span style="color:#64748B;">·</span>
                        <span style="color:#8B7BEA;">Offline AI</span>
                    </div>
                </div>
                <div class="grc-nav-section">Interface Mode</div>
                """
            )

        st.radio(
            "Interface Mode",
            options=list(VALID_INTERFACE_MODES),
            format_func=lambda m: "Beginner" if m == "beginner" else "Advanced",
            horizontal=True,
            key="sidebar_mode_radio",
            on_change=_on_mode_change,
            label_visibility="collapsed",
        )
        if interface_mode == "beginner":
            ui_theme.render_html('<div class="grc-mode-hint">Simplified view for everyday checks</div>')
            ui_theme.render_html('<div class="grc-nav-section">Menu</div>')

        active_ws = st.radio(
            "Navigation",
            options=WORKSPACE_KEYS,
            format_func=lambda k: nav_labels[k],
            key="sidebar_nav_radio",
            on_change=_on_workspace_change,
            label_visibility="collapsed",
        )
        st.session_state["active_workspace"] = active_ws

        status_slot = st.container()

        ollama_reachable, _, available_models = check_ollama_status(ollama_url, "")
        model_options = list(available_models) if available_models else [DEFAULT_LLM_MODEL, "qwen3:8b", "qwen3:1.7b"]
        cur_llm = st.session_state.get("cfg_llm_model", DEFAULT_LLM_MODEL)
        if cur_llm not in model_options:
            pref_default = (
                DEFAULT_LLM_MODEL
                if any(DEFAULT_LLM_MODEL.lower() in m.lower() for m in model_options)
                else ("qwen3:1.7b" if any("1.7b" in m for m in model_options) else DEFAULT_LLM_MODEL)
            )
            def_idx = next((i for i, opt in enumerate(model_options) if opt.lower().startswith(pref_default.lower())), 0)
            selected_llm = model_options[def_idx]
            st.session_state["cfg_llm_model"] = selected_llm
        else:
            selected_llm = cur_llm

        if interface_mode == "advanced":
            st.write("")
            with st.expander("⚙ Engine Configuration", expanded=False):
                if st.session_state.get("ollama_base_url") != ollama_url:
                    st.session_state["ollama_base_url"] = ollama_url
                prev_url = ollama_url
                ollama_url = st.text_input(
                    "Ollama Base URL",
                    key="ollama_base_url",
                    on_change=lambda: st.session_state.update({"cfg_ollama_url": st.session_state["ollama_base_url"]}),
                )
                url_ok, url_msg = compliance_core.validate_ollama_url(ollama_url)
                if not url_ok:
                    st.warning(f"⚠ {url_msg}")
                    ollama_reachable, available_models = False, []
                elif ollama_url != prev_url:
                    ollama_reachable, _, available_models = check_ollama_status(ollama_url, "")
                    model_options = list(available_models) if available_models else [DEFAULT_LLM_MODEL, "qwen3:8b", "qwen3:1.7b"]
                if st.session_state.get("llm_model_local") not in model_options:
                    st.session_state["llm_model_local"] = selected_llm if selected_llm in model_options else model_options[0]
                selected_llm = st.selectbox(
                    "Primary LLM Model",
                    options=model_options,
                    key="llm_model_local",
                    on_change=lambda: st.session_state.update({"cfg_llm_model": st.session_state["llm_model_local"]}),
                )
                if st.session_state.get("embed_model_local") != selected_embed:
                    st.session_state["embed_model_local"] = selected_embed
                selected_embed = st.text_input(
                    "Embedding Model ID",
                    key="embed_model_local",
                    on_change=lambda: st.session_state.update({"cfg_embed_model": st.session_state["embed_model_local"]}),
                )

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
        try:
            indexed_points, vector_dim = check_qdrant_status()
        except Exception as q_err:
            get_qdrant_client.clear()
            check_qdrant_status.clear()
            err_msg = str(q_err)
            if "already accessed by another instance" in err_msg.lower() or "alreadylocked" in err_msg.lower():
                st.error(
                    "⚠️ **Local Database Lock Active:** `./qdrant_db` is already open in another app window or background Python process. "
                    "Close the other app window/process, then refresh or click Rerun."
                )
            else:
                st.error(f"Could not open local Qdrant vector database: {err_msg}")
            st.stop()
            return
        is_index_compatible, compat_msg, index_meta = check_index_compatibility(selected_embed, active_embed_dim)

        ol_dot = "#10B981" if (ollama_reachable and model_available) else ("#F59E0B" if ollama_reachable else "#EF4444")
        qd_dot = "#10B981" if (indexed_points > 0 and is_index_compatible) else "#F59E0B"
        em_dot = "#10B981" if (embed_err is None and embed_model_instance is not None) else "#EF4444"

        with status_slot:
            if interface_mode == "beginner":
                ready_dot = "#10B981" if (ollama_reachable and model_available and indexed_points > 0 and is_index_compatible and embed_err is None) else "#F59E0B"
                ui_theme.render_html(
                    f"""
                    <div class="grc-conn-box">
                        <div style="font-size:9.5px; font-weight:600; letter-spacing:0.08em; color:#64748B; margin-bottom:4px;">QUICK STATUS</div>
                        <div class="grc-conn-row"><span>AI Service</span><span style="color:{ol_dot}; font-weight:600;">● {'Connected' if model_available else 'Needs Setup'}</span></div>
                        <div class="grc-conn-row"><span>Policy Search</span><span style="color:{qd_dot}; font-weight:600;">● {'Ready' if (indexed_points > 0 and is_index_compatible) else 'Needs Update'}</span></div>
                        <div class="grc-conn-row"><span>Overall</span><span style="color:{ready_dot}; font-weight:600;">● {'Ready to Check' if ready_dot == '#10B981' else 'Action Needed'}</span></div>
                    </div>
                    """
                )
            else:
                ui_theme.render_html(
                    f"""
                    <div class="adv-conn-panel">
                        <div style="display:flex; align-items:center; justify-content:space-between; margin-bottom:6px;">
                            <span style="font-size:11px; font-weight:600; color:#F1F5F9;">System Status</span>
                            <span style="font-size:8.5px; font-weight:600; letter-spacing:0.06em; color:#64748B;">SYSTEM CONNECTIONS</span>
                        </div>
                        <div class="adv-conn-row">
                            <span class="adv-conn-left">{ui_theme.lucide_svg("cpu", "#94A3B8", 13)}<span>Ollama ({html.escape(selected_llm)})</span></span>
                            <span class="grc-dot" style="background:{ol_dot}; width:7px; height:7px;"></span>
                        </div>
                        <div class="adv-conn-row">
                            <span class="adv-conn-left">{ui_theme.lucide_svg("database", "#94A3B8", 13)}<span>Qdrant Vector Store ({indexed_points})</span></span>
                            <span class="grc-dot" style="background:{qd_dot}; width:7px; height:7px;"></span>
                        </div>
                        <div class="adv-conn-row">
                            <span class="adv-conn-left">{ui_theme.lucide_svg("layers", "#94A3B8", 13)}<span>Local Embeddings ({active_embed_dim or 0}d)</span></span>
                            <span class="grc-dot" style="background:{em_dot}; width:7px; height:7px;"></span>
                        </div>
                    </div>
                    """
                )

    can_run = check_and_render_readiness(
        indexed_points=indexed_points,
        is_index_compatible=is_index_compatible,
        compat_msg=compat_msg,
        ollama_reachable=ollama_reachable,
        ollama_url=ollama_url,
        model_available=model_available,
        selected_llm=selected_llm,
        embed_err=embed_err,
        interface_mode=interface_mode,
    )

    # Shared Mode-Aware Workspace Dispatcher
    is_beginner = interface_mode == "beginner"
    if active_ws == "overview":
        if is_beginner:
            render_beginner_overview()
        else:
            render_advanced_overview()
    elif active_ws == "audit":
        fn = render_beginner_audit if is_beginner else render_advanced_audit
        fn(
            selected_embed=selected_embed,
            selected_llm=selected_llm,
            ollama_url=ollama_url,
            active_embed_dim=active_embed_dim,
            indexed_points=indexed_points,
            can_run=can_run,
        )
    elif active_ws == "policies":
        fn = render_beginner_policies if is_beginner else render_advanced_policies
        fn(
            selected_embed=selected_embed,
            selected_llm=selected_llm,
            ollama_url=ollama_url,
            ollama_reachable=ollama_reachable,
            embed_err=embed_err,
            indexed_points=indexed_points,
            vector_dim=vector_dim,
            index_meta=index_meta,
        )
    elif active_ws == "analytics":
        if is_beginner:
            render_beginner_analytics()
        else:
            render_advanced_analytics()
    elif active_ws == "drift":
        fn = render_beginner_drift if is_beginner else render_advanced_drift
        fn(
            selected_embed=selected_embed,
            selected_llm=selected_llm,
            ollama_url=ollama_url,
            active_embed_dim=active_embed_dim,
            indexed_points=indexed_points,
            can_run=can_run,
        )
    elif active_ws == "reports":
        if is_beginner:
            render_beginner_reports()
        else:
            render_advanced_reports()
    elif active_ws == "health":
        fn = render_beginner_health if is_beginner else render_advanced_health
        fn(
            ollama_url=ollama_url,
            ollama_reachable=ollama_reachable,
            available_models=available_models,
            selected_llm=selected_llm,
            model_available=model_available,
            selected_embed=selected_embed,
            active_embed_dim=active_embed_dim,
            embed_err=embed_err,
            indexed_points=indexed_points,
            vector_dim=vector_dim,
            is_index_compatible=is_index_compatible,
            compat_msg=compat_msg,
        )


if __name__ == "__main__":
    main()
