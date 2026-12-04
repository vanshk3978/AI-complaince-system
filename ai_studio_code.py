"""AI COMPLIANCE INTELLIGENCE — Governance & Policy Monitoring Platform.

Enterprise Midnight Intelligence interface built over the consolidated, 100% offline backend:
- Sidebar 7-Workspace Navigation (Overview, Compliance Audit, Policy Library,
  Intelligence & Analytics, Regulatory Drift, Reports & Certificates, System Health)
- Zero cloud AI dependencies (Local Ollama + HuggingFace Embeddings + Local Qdrant + SQLite + ReportLab)
- Full backward compatibility for existing test suites and headless verification.
"""

import os
import html
from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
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

# Load environment variables
load_dotenv()

APP_VERSION = "v2.5 Enterprise"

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

NAV_OPTIONS = [
    "◈ Overview",
    "◎ Compliance Audit",
    "▤ Policy Library",
    "⌘ Intelligence & Analytics",
    "⇄ Regulatory Drift",
    "▣ Reports & Certificates",
    "⚙ System Health",
]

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


# --- Shared Reusable UI Helpers ---

def _navigate_to(nav_label: str):
    """Callback-safe navigation switcher across the 7 platform workspaces."""
    if nav_label in NAV_OPTIONS:
        st.session_state["sidebar_nav_radio"] = nav_label


def _status_pill_html(status: str) -> str:
    """Render standardized semantic pill badge for compliance status."""
    s = str(status or "").upper()
    if s == "COMPLIANT":
        return '<span class="mi-pill mi-pill-ok">✓ COMPLIANT</span>'
    if s == "NON_COMPLIANT":
        return '<span class="mi-pill mi-pill-fail">✕ NON-COMPLIANT</span>'
    return '<span class="mi-pill mi-pill-warn">⚠ INSUFFICIENT EVIDENCE</span>'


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
) -> bool:
    """Validate backend readiness and render structured Midnight Intelligence alerts when blocked."""
    if indexed_points == 0:
        st.warning("⚠ Vector Index Empty — Open **▤ Policy Library** and rebuild the Qdrant vector index before running audits.")
        return False
    if not is_index_compatible:
        st.warning(f"⚠ Index Incompatible — {compat_msg}")
        return False
    if not ollama_reachable:
        st.error(f"✕ Ollama Disconnected — Start local Ollama service at `{ollama_url}`.")
        return False
    if not model_available:
        st.warning(f"⚠ LLM Model Unavailable — Model `{selected_llm}` is not installed in Ollama.")
        return False
    if embed_err is not None:
        st.error(f"✕ Embedding Model Unavailable — {embed_err}")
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
                    type="primary",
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
                label="↗ Export CSV",
                data=csv_text,
                file_name=f"compliance_{scope}_{stable_tag}.csv",
                mime="text/csv",
                type="secondary",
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
                label="↗ Export JSON",
                data=json_text,
                file_name=f"compliance_{scope}_{stable_tag}.json",
                mime="application/json",
                type="secondary",
                key=f"{key_prefix}_json",
                use_container_width=True,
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
                use_container_width=True,
            )
            st.caption(ineligible_msg)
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
                    type="primary",
                    key=f"{key_prefix}_panel_pdf",
                    use_container_width=True,
                )
            except Exception as err:
                st.error(f"PDF export error: {err}")

        st.markdown("<hr class='mi-divider'>", unsafe_allow_html=True)
        st.caption("Structured Data Formats")
        d1, d2 = st.columns(2)
        with d1:
            try:
                csv_text = audit_db.generate_report(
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
                    use_container_width=True,
                )
            except Exception as err:
                st.error(f"CSV error: {err}")
        with d2:
            try:
                json_text = audit_db.generate_report(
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
                    use_container_width=True,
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
                    attr_note = ""
                    if finding.get("attribution_status") == "corrected":
                        attr_note = " *(source auto-corrected from evidence chunk)*"
                    elif finding.get("attribution_status") == "auto_resolved":
                        attr_note = " *(source resolved from chunk)*"
                    st.markdown(f"**Finding #{idx+1}: {prov}** `({src_doc})`{attr_note}")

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
                    st.write(f"**Corrective Action:** {finding.get('recommended_action') or 'None'}")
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
        with st.expander(f"▤ Policy Citations & Retrieved Context ({len(retrieved_nodes)} chunks across {docs_count} documents)", expanded=False):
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
                parts = []
                if hyb is not None:
                    parts.append(f"Hybrid: {hyb:.4f}")
                if sem is not None:
                    parts.append(f"Semantic: {sem:.4f}")
                if matched:
                    parts.append(f"Terms: {', '.join(matched[:4])}")
                score_str = f" ({' | '.join(parts)})" if parts else ""
                st.markdown(f"**{html.escape(doc_name)}**{html.escape(score_str)}")
                st.text(node.get_content())

    with st.expander("⏱ Execution Telemetry Breakdown", expanded=False):
        st.caption(
            f"Retrieval & ranking: {timings.get('retrieval_s', 0)}s | "
            f"Local LLM reasoning: {timings.get('llm_s', 0)}s | "
            f"Citation verification: {timings.get('verify_s', 0)}s | "
            f"Total: {timings.get('total_s', 0)}s | Model: {selected_llm}"
        )


# --- Workspace 1: ◈ Overview Dashboard ---

def render_overview_view():
    """Executive Midnight Intelligence Overview backed 100% by real SQLite records."""
    ui_theme.render_page_header(
        kicker="AI COMPLIANCE INTELLIGENCE",
        title="Governance & Policy Monitoring Platform",
        subtitle="Monitor compliance. Detect risks. Verify evidence.",
        icon_name="grid",
    )

    # Quick Action Strip
    qa1, qa2, qa3 = st.columns(3)
    qa1.button("◎ Initiate Compliance Audit", type="primary", on_click=_navigate_to, args=("◎ Compliance Audit",), use_container_width=True, key="ov_btn_audit")
    qa2.button("⇄ Launch Regulatory Drift Scan", type="secondary", on_click=_navigate_to, args=("⇄ Regulatory Drift",), use_container_width=True, key="ov_btn_drift")
    qa3.button("▣ Reports & Certificates", type="secondary", on_click=_navigate_to, args=("▣ Reports & Certificates",), use_container_width=True, key="ov_btn_reports")

    st.write("")
    records = audit_db.get_audit_records(limit=1000)
    health_stats = audit_db.calculate_health_score()
    analytics = ui_theme.compute_dashboard_analytics(records, health_stats)

    # 4 Enterprise KPI Cards
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        ui_theme.render_kpi_card(
            symbol_title="◈ Total Audits",
            value=analytics["total_audits"],
            description="Persisted regulatory evaluations",
            accent_color="#3B82F6",
            icon_name="activity",
        )
    with k2:
        ui_theme.render_kpi_card(
            symbol_title="✓ Compliant Findings",
            value=analytics["compliant_findings"],
            description=f"Across {analytics['compliant_audits']} passing audit(s)",
            accent_color="#10B981",
            icon_name="check",
        )
    with k3:
        ui_theme.render_kpi_card(
            symbol_title="✕ Non-Compliant Findings",
            value=analytics["non_compliant_findings"],
            description=f"Across {analytics['non_compliant_audits']} flagged audit(s)",
            accent_color="#EF4444",
            icon_name="x",
        )
    with k4:
        ui_theme.render_kpi_card(
            symbol_title="⬡ High-Risk Findings",
            value=analytics["high_risk_findings"],
            description="Critical & high-severity conflicts",
            accent_color="#F59E0B",
            icon_name="risk",
        )

    st.write("")

    # Compliance Health & Evidence Breakdown Section
    score_pct = health_stats["health_score_pct"]
    rating_lbl = health_stats["rating_label"]
    rating_col = health_stats["rating_color"]

    with st.container(border=True):
        st.markdown(f"<div class='mi-section-title'>{ui_theme.lucide_svg('shield', '#22D3EE', 17)} Compliance Health &amp; Evidence Integrity</div>", unsafe_allow_html=True)
        h_left, h_mid, h_right = st.columns([1.2, 1.4, 1.4])
        with h_left:
            st.markdown(
                f"""
                <div style="padding:10px 4px;">
                    <div style="font-size:44px; font-weight:800; color:{rating_col}; line-height:1;">{score_pct}%</div>
                    <div style="font-size:12px; font-weight:700; color:{rating_col}; margin-top:6px; letter-spacing:0.06em;">{html.escape(rating_lbl)}</div>
                    <div style="font-size:12px; color:#94A3B8; margin-top:6px;">
                        Evaluated: {analytics['compliant_audits'] + analytics['non_compliant_audits']} • Inconclusive: {analytics['insufficient_audits']}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with h_mid:
            st.metric("Verified Evidence", f"{analytics['verified_pct']}%", f"{analytics['verified_count']} verbatim citations")
            st.metric("Partial Evidence", f"{analytics['partial_pct']}%", f"{analytics['partial_count']} anchor/overlap")
        with h_right:
            st.metric("Unverified Evidence", f"{analytics['unverified_pct']}%", f"{analytics['unverified_count']} flagged unverified")
            st.metric("Total Findings Analysed", analytics["total_findings_analysed"])

    # Risk Intelligence Section (Distribution + Trend Chart)
    st.write("")
    rc1, rc2 = st.columns(2, gap="medium")
    with rc1:
        with st.container(border=True):
            st.markdown(f"<div class='mi-section-title'>{ui_theme.lucide_svg('risk', '#F59E0B', 17)} Risk Distribution (Critical / High / Medium / Low)</div>", unsafe_allow_html=True)
            if analytics["total_audits"] == 0:
                st.info("No persisted audits yet. Run your first audit in **◎ Compliance Audit**.")
            else:
                st.altair_chart(ui_theme.build_risk_distribution_chart(analytics["risk_counts"]), use_container_width=True)
    with rc2:
        with st.container(border=True):
            st.markdown(f"<div class='mi-section-title'>{ui_theme.lucide_svg('analytics', '#3B82F6', 17)} Audit Risk &amp; Posture Trend</div>", unsafe_allow_html=True)
            if not analytics["trend_rows"]:
                st.info("Insufficient audit history to plot trend.")
            else:
                st.altair_chart(ui_theme.build_trend_chart(analytics["trend_rows"]), use_container_width=True)

    # Recent Audit Activity Table + Quick Inspector
    with st.container(border=True):
        st.markdown(f"<div class='mi-section-title'>{ui_theme.lucide_svg('report', '#22D3EE', 17)} Recent Audit Activity</div>", unsafe_allow_html=True)
        if not analytics["activity_rows"]:
            st.info("No audit records recorded yet.")
        else:
            df_recent = pd.DataFrame(analytics["activity_rows"][:10])
            st.dataframe(df_recent, use_container_width=True, hide_index=True)

            selected_id = st.selectbox(
                "View Audit Record Details",
                options=[r["id"] for r in records[:15]],
                format_func=lambda aid: next(
                    (f"Audit #{x['id']} — {x.get('regulation_title', 'Check')[:55]} ({x['status']})" for x in records if x["id"] == aid),
                    str(aid),
                ),
                key="overview_inspect_id",
            )
            inspected = audit_db.get_audit_by_id(selected_id)
            if inspected:
                st.markdown(
                    f"**Audit #{inspected['id']}** &nbsp;|&nbsp; {_status_pill_html(inspected['status'])} &nbsp;|&nbsp; "
                    f"{_risk_pill_html(ui_theme.classify_record_risk(inspected))} &nbsp;|&nbsp; 🕒 `{inspected['timestamp']}`",
                    unsafe_allow_html=True,
                )
                st.write(f"**Summary:** {inspected.get('reason', 'N/A')}")
                render_unified_export_bar(scope="single", audit_id=inspected["id"], key_prefix=f"ov_exp_{inspected['id']}")


# --- Workspace 2: ◎ Compliance Audit (3-Stage Enterprise Workflow) ---

def render_compliance_audit_view(
    selected_embed: str,
    selected_llm: str,
    ollama_url: str,
    active_embed_dim: Optional[int],
    indexed_points: int,
    can_run: bool,
):
    """3-Stage Compliance Audit Workflow preserving all Single, Multi-Clause, Multi-PDF & Suite logic."""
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
            input_source = st.radio(
                "Input Source",
                options=[
                    "✍️ Direct Statutory Text / Clauses",
                    "▤ Upload Regulatory Documents (PDF / TXT / MD)",
                    "▣ Curated Compliance Benchmark Suites",
                ],
                key="unified_input_source_radio",
            )

            if input_source == "✍️ Direct Statutory Text / Clauses":
                st.caption("Supported: Plain legal text or multi-clause input separated by `---`.")
                raw_text = st.text_area(
                    "Regulatory Mandate Text",
                    value=DEFAULT_MOCK_REGULATION,
                    height=220,
                    key="unified_raw_text",
                )
                prepared_items = prepare_regulatory_items("text", raw_text=raw_text)
                if len(prepared_items) > 1:
                    st.info(f"Detected **{len(prepared_items)} clauses** separated by `---` (Batch mode).")
                    source_summary_label = f"Multi-Clause Text ({len(prepared_items)} clauses)"
                elif len(prepared_items) == 1:
                    source_summary_label = prepared_items[0]["title"]

            elif input_source == "▤ Upload Regulatory Documents (PDF / TXT / MD)":
                st.caption("Supported formats: `.pdf`, `.txt`, `.md` • Up to 2 GB • Single or multiple documents.")
                uploaded_reg_files = st.file_uploader(
                    "Drag and drop regulatory document(s)",
                    type=["pdf", "txt", "md"],
                    accept_multiple_files=True,
                    key="unified_reg_file_uploader",
                )
                if not uploaded_reg_files:
                    st.info("Upload one or more regulatory files above to inspect metadata and run analysis.")
                else:
                    file_meta_rows = [
                        {"Document": uf.name, "Type": uf.name.split(".")[-1].upper(), "Size": format_file_size(getattr(uf, "size", 0))}
                        for uf in uploaded_reg_files
                    ]
                    st.dataframe(pd.DataFrame(file_meta_rows), use_container_width=True, hide_index=True)

                    strategy = "individual"
                    if len(uploaded_reg_files) > 1:
                        strategy_choice = st.radio(
                            "Multi-Document Evaluation Strategy",
                            options=[
                                "Audit Each Document Separately (Batch)",
                                "Merge & Audit All Documents Together",
                            ],
                            key="unified_multi_pdf_strategy",
                        )
                        strategy = "merge" if strategy_choice.startswith("Merge") else "individual"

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
                suite_choice = st.selectbox(
                    "Select Compliance Benchmark Suite",
                    options=list(BATCH_REGULATION_SUITES.keys()),
                    key="unified_suite_choice",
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
            run_btn = st.button(action_label, type="primary" if can_run else "secondary", disabled=not can_run, key="btn_unified_run", use_container_width=True)

            if run_btn:
                if not prepared_items:
                    st.error("No valid regulatory text or readable document supplied in Step 01.")
                else:
                    try:
                        index = get_compliance_index(selected_embed, COLLECTION_NAME)
                        llm = get_ollama_llm(selected_llm, ollama_url)
                        if len(prepared_items) == 1:
                            with st.spinner(f"Executing full-corpus hybrid retrieval & local audit ({selected_llm})..."):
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
                            st.toast(f"Audit saved (#{res['audit_id']})", icon="✓")
                        else:
                            progress_bar = st.progress(0.0, text="Initializing batch audit pipeline...")
                            batch_out = ComplianceAuditEngine.run_batch_audit(
                                items=prepared_items,
                                index=index,
                                llm=llm,
                                total_indexed_points=indexed_points,
                                selected_llm=selected_llm,
                                selected_embed=selected_embed,
                                active_embed_dim=active_embed_dim,
                                progress_callback=lambda s, t, ttl: progress_bar.progress(s / t, text=f"Auditing ({s}/{t}): {ttl}..."),
                                save_to_db=True,
                            )
                            progress_bar.progress(1.0, text="✓ Batch compliance evaluation completed.")
                            st.session_state["last_audit_view"] = {
                                "mode": "batch",
                                "batch_out": batch_out,
                                "source_summary_label": source_summary_label,
                            }
                    except Exception as err:
                        st.error(f"Compliance engine error: {err}")

        # Render Persisted Audit Results cleanly across download reruns
        persisted = st.session_state.get("last_audit_view")
        if not persisted:
            st.info("Configure document selection and initiate an audit to review structured findings, verified citations, and exportable certificates.")
        elif persisted["mode"] == "single":
            res = persisted["res"]
            if "raw_output" in res["structured_res"]:
                st.warning("⚠ AI response required recovery parsing. Review executive summary carefully.")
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
                        st.caption(f"{icon} [{f.get('source_document')}] {f.get('discrepancy')}")


# --- Workspace 3: ▤ Policy Library ---

def render_policy_library_view(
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

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Policy Files", len(policy_files))
    c2.metric("Indexed Documents", len(indexed_docs))
    c3.metric("Qdrant Vector Points", indexed_points)
    c4.metric("Vector Dimension", f"{vector_dim or 384}-dim")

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
                        st.warning(f"Skipped empty file: `{clean_name}`")
                        processed_uploads.add(upload_sig)
                        continue
                    target_path = os.path.abspath(os.path.join(POLICIES_DIR, clean_name))
                    if not target_path.startswith(policies_abs):
                        st.error(f"Invalid path detected: {clean_name}")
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
                    st.success(f"✓ Staged {saved_count} file(s). Click **Rebuild Vector Index** to index.")

    with act_col:
        with st.container(border=True):
            st.markdown("<div class='mi-section-title'>Vector Index Orchestration</div>", unsafe_allow_html=True)
            st.caption(f"Chunking: `512 tokens / 64 overlap` • Model: `{selected_embed}`")
            if st.button("⟳ Rebuild Vector Index", type="primary", use_container_width=True, key="btn_rebuild_index_lib"):
                if not ollama_reachable:
                    st.error("Ollama service is unavailable. Start Ollama before indexing.")
                elif embed_err is not None:
                    st.error(f"Embedding initialization failed: {embed_err}")
                else:
                    with st.spinner("Chunking policies & updating Qdrant vector index..."):
                        try:
                            num_chunks, indexed_names = run_ingestion(selected_embed, selected_llm, ollama_url)
                            st.success(f"✓ Indexed {num_chunks} chunks across {len(indexed_names)} policy documents.")
                            get_compliance_query_engine.clear()
                            get_compliance_index.clear()
                            check_qdrant_status.clear()
                            st.rerun()
                        except Exception as err:
                            st.error(f"Ingestion failed: {err}")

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
                preview_text = extract_text_from_file(fp)[:2000]
                st.text_area("Extracted Policy Preview", value=preview_text, height=130, disabled=True, key=f"prev_{filename}")

                c_chk, c_del = st.columns([1.5, 1])
                with c_chk:
                    confirm_del = st.checkbox("Confirm document removal", key=f"chk_del_{filename}")
                with c_del:
                    if st.button("✕ Delete Policy", key=f"btn_del_{filename}", disabled=not confirm_del, use_container_width=True):
                        try:
                            os.remove(fp)
                            get_compliance_query_engine.clear()
                            get_compliance_index.clear()
                            check_qdrant_status.clear()
                            st.toast(f"Deleted {filename}", icon="✓")
                            st.rerun()
                        except Exception as del_err:
                            st.error(f"Delete failed: {del_err}")


# --- Workspace 4: ⌘ Intelligence & Analytics ---

def render_analytics_view():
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
                st.altair_chart(ui_theme.build_risk_distribution_chart(analytics["risk_counts"]), use_container_width=True)
            else:
                st.info("No audit records.")
    with ch2:
        with st.container(border=True):
            st.markdown("<div class='mi-section-title'>✓ Evidence Quality Breakdown</div>", unsafe_allow_html=True)
            if analytics["total_findings_analysed"]:
                st.altair_chart(ui_theme.build_evidence_quality_chart(analytics), use_container_width=True)
            else:
                st.info("No citations analysed yet.")
    with ch3:
        with st.container(border=True):
            st.markdown("<div class='mi-section-title'>⌘ Historical Posture Trend</div>", unsafe_allow_html=True)
            if analytics["trend_rows"]:
                st.altair_chart(ui_theme.build_trend_chart(analytics["trend_rows"]), use_container_width=True)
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
            st.dataframe(hr_df, use_container_width=True, hide_index=True)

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
                    st.markdown(f"- **Finding #{idx+1} ({f.get('regulatory_provision', 'Provision')})** `[{f.get('source_document', 'Context')}]` — `{ver_tag}`")
                    if f.get("exact_quotation") and f.get("exact_quotation") != "None":
                        st.caption(f'Policy Quote: "{f.get("exact_quotation")}"')
                    st.write(f"Explanation: {f.get('discrepancy', 'N/A')}")

            c_pdf, c_del = st.columns([2.8, 1])
            with c_pdf:
                eligible, inelig_msg = audit_db.is_certificate_eligible(rec)
                if not eligible:
                    st.button(
                        "⚠ Certificate Unavailable (Incomplete Audit)",
                        disabled=True,
                        key=f"dl_pdf_disabled_{rec['id']}",
                        help=inelig_msg,
                        use_container_width=True,
                    )
                else:
                    btn_lbl = "▣ Download PDF Certificate" if status == "COMPLIANT" else "▣ Download Discrepancy Report (PDF)"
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
                        st.error(f"PDF export failed for Audit #{rec['id']}: {err}")
            with c_del:
                if st.button("✕ Delete", key=f"del_rec_{rec['id']}", use_container_width=True):
                    audit_db.delete_audit_record(rec["id"])
                    st.toast(f"Deleted Audit #{rec['id']}", icon="✓")
                    st.rerun()

    with st.expander("⚙ Database Maintenance (Purge History)", expanded=False):
        st.warning("This permanently removes all saved records from `audit_history.db`.")
        confirm_purge = st.checkbox("I confirm wiping all saved audit history.", key="confirm_purge_audits")
        if st.button("Purge All Records", type="secondary", disabled=not confirm_purge):
            count = audit_db.clear_all_audits()
            st.success(f"Purged {count} record(s).")
            st.rerun()


# --- Workspace 5: ⇄ Regulatory Drift ---

def render_drift_view(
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
    for col, (label, info) in zip(b_cols, DRIFT_PRESETS.items()):
        # Look up latest matching audit record by title or benchmark text snippet (no fabricated states!)
        matching = [
            r for r in all_records
            if info["title"].lower() in (r.get("regulation_title") or "").lower()
            or label.split("(")[0].strip().lower() in (r.get("regulation_title") or "").lower()
        ]
        latest = matching[0] if matching else None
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
        if st.button("⇄ Initiate Full Regulatory Drift Sweep", type="primary" if can_run else "secondary", disabled=not can_run, key="btn_run_full_drift", use_container_width=True):
            try:
                index = get_compliance_index(selected_embed, COLLECTION_NAME)
                llm = get_ollama_llm(selected_llm, ollama_url)
                sweep_items = [{"title": f"Drift Scan: {info['title']}", "text": info["text"]} for info in DRIFT_PRESETS.values()]
                progress = st.progress(0.0, text="Screening benchmarks...")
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
                progress.progress(1.0, text="✓ Full regulatory drift sweep completed.")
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

        if st.button("⇄ Evaluate Drift Impact", type="primary" if can_run else "secondary", disabled=not can_run, key="btn_run_drift", use_container_width=True):
            if not eval_text.strip():
                st.error("Please enter regulatory text to evaluate.")
            else:
                try:
                    with st.spinner("Evaluating regulatory drift across indexed corpus..."):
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
                        st.toast(f"Drift check saved (#{res['audit_id']})", icon="✓")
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
    drift_hist = [r for r in all_records if "drift" in (r.get("regulation_title") or "").lower() or "act" in (r.get("regulation_title") or "").lower()]
    if drift_hist:
        with st.expander(f"Historical Drift Evaluations ({len(drift_hist)} records)", expanded=False):
            st.dataframe(
                pd.DataFrame([
                    {"Audit ID": r["id"], "Timestamp": r["timestamp"], "Benchmark": r.get("regulation_title"), "Status": r["status"], "Risk": ui_theme.classify_record_risk(r)}
                    for r in drift_hist[:20]
                ]),
                use_container_width=True,
                hide_index=True,
            )


# --- Workspace 6: ▣ Reports & Certificates ---

def render_reports_view():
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
                    st.markdown(
                        f"""
                        <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:8px; margin-bottom:10px;">
                            <span style="font-size:12px; font-weight:700; color:#94A3B8; letter-spacing:0.06em;">AUDIT RECORD #{rec['id']}</span>
                            <div style="display:flex; gap:6px; align-items:center;">
                                {_status_pill_html(rec['status'])}
                                {_risk_pill_html(risk_lbl)}
                            </div>
                        </div>
                        <div style="font-size:16px; font-weight:600; color:#F8FAFC; line-height:1.35; margin-bottom:8px;">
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
                        """,
                        unsafe_allow_html=True,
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
                    use_container_width=True,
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
                    use_container_width=True,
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


# --- Workspace 7: ⚙ System Health ---

def render_system_health_view(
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
        if st.button("⟳ Refresh Telemetry", type="secondary", key="btn_refresh_health", use_container_width=True):
            check_ollama_status.clear()
            check_qdrant_status.clear()
            st.rerun()

    policy_files = [f for f in sorted(os.listdir(POLICIES_DIR)) if os.path.isfile(os.path.join(POLICIES_DIR, f))]

    # Probe SQLite DB directly
    sqlite_status = "Connected"
    sqlite_err = None
    last_audit_info = "Untested (no audits recorded)"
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
            s_pill = '<span class="mi-pill mi-pill-ok">✓ Connected</span>' if sqlite_err is None else '<span class="mi-pill mi-pill-fail">✕ Unavailable</span>'
            st.markdown(f"**SQLite Audit DB** &nbsp; {s_pill}", unsafe_allow_html=True)
            st.caption(f"Records: `{total_db_records}` • Path: `audit_history.db`")
            st.caption(f"Last Audit: {last_audit_info}")
    with r2_c3:
        with st.container(border=True):
            p_pill = '<span class="mi-pill mi-pill-ok">✓ Loaded</span>' if policy_files else '<span class="mi-pill mi-pill-warn">⚠ Empty</span>'
            st.markdown(f"**Ingested Policies** &nbsp; {p_pill}", unsafe_allow_html=True)
            st.caption(f"Policy Files in Corpus: `{len(policy_files)}`")
            st.caption(", ".join(policy_files[:4]) if policy_files else "None")


# --- Main Entrypoint ---

def main():
    initialize_directories()
    ui_theme.inject_midnight_theme()

    if "sidebar_nav_radio" not in st.session_state:
        st.session_state["sidebar_nav_radio"] = NAV_OPTIONS[0]

    # Sidebar: Branding + 7-Section Navigation + Quick Model & Connection Status
    with st.sidebar:
        st.markdown(
            f"""
            <div class="mi-brand-box">
                <div style="display:flex; align-items:center; gap:9px;">
                    {ui_theme.lucide_svg("shield", "#3B82F6", 20)}
                    <div>
                        <p class="mi-brand-title">AI COMPLIANCE INTELLIGENCE</p>
                        <p class="mi-brand-sub">Governance &amp; Policy Monitoring</p>
                    </div>
                </div>
                <span class="mi-version-pill">{APP_VERSION} • Offline Local AI</span>
            </div>
            <div class="mi-nav-label">Workspaces</div>
            """,
            unsafe_allow_html=True,
        )

        active_nav = st.radio(
            "Navigation",
            options=NAV_OPTIONS,
            key="sidebar_nav_radio",
            label_visibility="collapsed",
        )

        st.markdown("<hr class='mi-divider'>", unsafe_allow_html=True)

        # Engine Configuration (clearly separated below workspace navigation)
        with st.expander("⚙ Engine Configuration", expanded=False):
            ollama_url = st.text_input("Ollama Base URL", value=OLLAMA_BASE_URL, key="ollama_base_url")
            ollama_reachable, _, available_models = check_ollama_status(ollama_url, "")
            model_options = list(available_models) if available_models else [DEFAULT_LLM_MODEL, "qwen3:8b", "qwen3:1.7b"]
            pref_default = "qwen3:1.7b" if any("1.7b" in m for m in model_options) else DEFAULT_LLM_MODEL
            def_idx = next((i for i, opt in enumerate(model_options) if opt.lower().startswith(pref_default.lower())), 0)
            selected_llm = st.selectbox("Primary LLM Model", options=model_options, index=def_idx, key="llm_model_local")
            selected_embed = st.text_input("Embedding Model ID", value=DEFAULT_EMBEDDING_MODEL, key="embed_model_local")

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

        # Compact Live Connection Indicators in Sidebar
        ol_dot = "#10B981" if (ollama_reachable and model_available) else ("#F59E0B" if ollama_reachable else "#EF4444")
        qd_dot = "#10B981" if (indexed_points > 0 and is_index_compatible) else "#F59E0B"
        em_dot = "#10B981" if (embed_err is None and embed_model_instance is not None) else "#EF4444"

        st.markdown(
            f"""
            <div class="mi-sidebar-conn-card">
                <div style="font-size:10px; font-weight:700; letter-spacing:0.08em; color:#64748B; margin-bottom:5px;">SYSTEM CONNECTIONS</div>
                <div class="mi-sidebar-status"><span>Ollama ({html.escape(selected_llm)})</span><span style="color:{ol_dot}; font-weight:600;">● {'Online' if model_available else ('Model Missing' if ollama_reachable else 'Offline')}</span></div>
                <div class="mi-sidebar-status"><span>Qdrant Vectors</span><span style="color:{qd_dot}; font-weight:600;">● {indexed_points} pts</span></div>
                <div class="mi-sidebar-status"><span>Embeddings</span><span style="color:{em_dot}; font-weight:600;">● {active_embed_dim or 0}-dim</span></div>
            </div>
            """,
            unsafe_allow_html=True,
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
    )

    # Route cleanly to the 7 Workspaces
    if active_nav == "◈ Overview":
        render_overview_view()
    elif active_nav == "◎ Compliance Audit":
        render_compliance_audit_view(
            selected_embed=selected_embed,
            selected_llm=selected_llm,
            ollama_url=ollama_url,
            active_embed_dim=active_embed_dim,
            indexed_points=indexed_points,
            can_run=can_run,
        )
    elif active_nav == "▤ Policy Library":
        render_policy_library_view(
            selected_embed=selected_embed,
            selected_llm=selected_llm,
            ollama_url=ollama_url,
            ollama_reachable=ollama_reachable,
            embed_err=embed_err,
            indexed_points=indexed_points,
            vector_dim=vector_dim,
            index_meta=index_meta,
        )
    elif active_nav == "⌘ Intelligence & Analytics":
        render_analytics_view()
    elif active_nav == "⇄ Regulatory Drift":
        render_drift_view(
            selected_embed=selected_embed,
            selected_llm=selected_llm,
            ollama_url=ollama_url,
            active_embed_dim=active_embed_dim,
            indexed_points=indexed_points,
            can_run=can_run,
        )
    elif active_nav == "▣ Reports & Certificates":
        render_reports_view()
    elif active_nav == "⚙ System Health":
        render_system_health_view(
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
