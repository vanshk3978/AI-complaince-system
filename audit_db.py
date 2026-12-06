"""Audit History & Compliance Analytics Database Module.

Provides SQLite persistence, filtering, statistical aggregations, and export
capabilities for compliance audit records across the application lifecycle.
"""

import os
import re
import json
import sqlite3
import csv
import io
from datetime import datetime
from contextlib import contextmanager
from typing import Optional, List, Dict, Any, Tuple, Generator

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch

DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_history.db")
_INITIALIZED_DBS: set[str] = set()


@contextmanager
def get_db_connection(db_path: Optional[str] = None) -> Generator[sqlite3.Connection, None, None]:
    """Yield a configured SQLite connection and ensure connection is closed explicitly."""
    path = db_path or DEFAULT_DB_PATH
    conn = sqlite3.connect(path, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_audit_db(db_path: Optional[str] = None):
    """Initialize the audit history database schema and indexes (fast-pathed once per DB file)."""
    path = db_path or DEFAULT_DB_PATH
    abs_path = os.path.abspath(path)
    if abs_path in _INITIALIZED_DBS and os.path.exists(abs_path) and os.path.getsize(abs_path) > 0:
        return
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    with get_db_connection(path) as conn:
        cursor = conn.cursor()
        try:
            cursor.execute("PRAGMA journal_mode=WAL")
        except sqlite3.Error:
            pass
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                regulation_title TEXT,
                regulation_text TEXT NOT NULL,
                status TEXT NOT NULL,
                reason TEXT,
                findings TEXT,
                recommended_action TEXT,
                model_used TEXT,
                embedding_model TEXT,
                vector_dim INTEGER,
                chunks_retrieved INTEGER,
                execution_time_seconds REAL,
                policy_sources TEXT
            )
            """
        )
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_audit_status ON audit_history(status)")
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_history(timestamp DESC)")
        conn.commit()
    _INITIALIZED_DBS.add(abs_path)


def save_audit_record(
    regulation_text: str,
    status: str,
    reason: str,
    findings: Optional[List[Dict[str, Any]]] = None,
    recommended_action: Optional[str] = None,
    regulation_title: Optional[str] = None,
    model_used: str = "qwen3:1.7b",
    embedding_model: str = "BAAI/bge-small-en-v1.5",
    vector_dim: Optional[int] = 384,
    chunks_retrieved: int = 2,
    execution_time_seconds: float = 0.0,
    db_path: Optional[str] = None,
) -> int:
    """Save a completed compliance audit execution record into the SQLite database."""
    init_audit_db(db_path)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Auto-extract a title if none provided
    if not regulation_title:
        first_line = regulation_text.strip().split("\n")[0][:80]
        regulation_title = first_line if first_line else "Ad-hoc Regulatory Check"

    findings = findings or []
    findings_json = json.dumps(findings, ensure_ascii=False)

    # Extract unique policy document sources from verified findings
    sources = set()
    for f in findings:
        doc = f.get("source_document")
        if doc and doc not in ("N/A", "Internal Policy Context", "None"):
            sources.add(doc)
    policy_sources_json = json.dumps(sorted(list(sources)), ensure_ascii=False)

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO audit_history (
                timestamp,
                regulation_title,
                regulation_text,
                status,
                reason,
                findings,
                recommended_action,
                model_used,
                embedding_model,
                vector_dim,
                chunks_retrieved,
                execution_time_seconds,
                policy_sources
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_str,
                regulation_title,
                regulation_text.strip(),
                status.strip().upper(),
                reason or "",
                findings_json,
                recommended_action or "",
                model_used,
                embedding_model,
                vector_dim or 0,
                chunks_retrieved,
                round(float(execution_time_seconds), 3),
                policy_sources_json,
            ),
        )
        conn.commit()
        return cursor.lastrowid


def _deserialize_audit_row(row: sqlite3.Row) -> Dict[str, Any]:
    """Convert an audit_history SQLite Row into a typed dict with parsed JSON fields."""
    d = dict(row)
    try:
        d["findings"] = json.loads(d["findings"]) if d["findings"] else []
    except Exception:
        d["findings"] = []
    try:
        d["policy_sources"] = json.loads(d["policy_sources"]) if d["policy_sources"] else []
    except Exception:
        d["policy_sources"] = []
    return d


def get_audit_records(
    status_filter: Optional[str] = None,
    search_query: Optional[str] = None,
    limit: int = 100,
    offset: int = 0,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Retrieve filtered audit history records ordered by recency."""
    init_audit_db(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()

        query = "SELECT * FROM audit_history WHERE 1=1"
        params: List[Any] = []

        if status_filter and status_filter.upper() != "ALL":
            query += " AND status = ?"
            params.append(status_filter.upper())

        if search_query and search_query.strip():
            query += " AND (regulation_title LIKE ? OR regulation_text LIKE ? OR reason LIKE ? OR recommended_action LIKE ?)"
            term = f"%{search_query.strip()}%"
            params.extend([term, term, term, term])

        query += " ORDER BY id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])

        cursor.execute(query, params)
        rows = cursor.fetchall()
        return [_deserialize_audit_row(r) for r in rows]


def get_audit_records_by_ids(audit_ids: List[int], db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    """Retrieve specific audit records matching the given IDs, preserving descending recency."""
    if not audit_ids:
        return []
    init_audit_db(db_path)
    placeholders = ",".join("?" for _ in audit_ids)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            f"SELECT * FROM audit_history WHERE id IN ({placeholders}) ORDER BY id DESC",
            tuple(audit_ids),
        )
        rows = cursor.fetchall()
        return [_deserialize_audit_row(r) for r in rows]


def get_audit_by_id(audit_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Fetch a single audit record by its primary key ID."""
    init_audit_db(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM audit_history WHERE id = ?", (audit_id,))
        row = cursor.fetchone()
        return _deserialize_audit_row(row) if row else None


def delete_audit_record(audit_id: int, db_path: Optional[str] = None) -> bool:
    """Delete a specific audit record."""
    init_audit_db(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM audit_history WHERE id = ?", (audit_id,))
        conn.commit()
        return cursor.rowcount > 0


def clear_all_audits(db_path: Optional[str] = None) -> int:
    """Purge all audit records from the table."""
    init_audit_db(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM audit_history")
        deleted = cursor.rowcount
        conn.commit()
        return deleted


def calculate_health_score(db_path: Optional[str] = None) -> Dict[str, Any]:
    """Calculate aggregate compliance health score, risk ratings, evidence reliability, and trend."""
    init_audit_db(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT status, policy_sources, findings FROM audit_history ORDER BY id DESC")
        rows = cursor.fetchall()

    total_audits = len(rows)
    if total_audits == 0:
        return {
            "total_audits": 0,
            "compliant_count": 0,
            "non_compliant_count": 0,
            "insufficient_count": 0,
            "health_score_pct": 100.0,
            "rating_label": "UNTESTED",
            "rating_color": "#94a3b8",
            "high_risk_policies": [],
            "recent_trend": [],
            "evidence_verified_count": 0,
            "evidence_unverified_count": 0,
            "evidence_verification_rate_pct": 100.0,
        }

    compliant_count = sum(1 for r in rows if r["status"] == "COMPLIANT")
    non_compliant_count = sum(1 for r in rows if r["status"] == "NON_COMPLIANT")
    insufficient_count = sum(1 for r in rows if r["status"] == "INSUFFICIENT_EVIDENCE")

    evaluated = compliant_count + non_compliant_count
    health_score_pct = round((compliant_count / evaluated) * 100, 1) if evaluated > 0 else 50.0

    if health_score_pct >= 90:
        rating_label = "EXCELLENT (LOW RISK)"
        rating_color = "#10b981"
    elif health_score_pct >= 75:
        rating_label = "MODERATE COMPLIANCE"
        rating_color = "#3b82f6"
    elif health_score_pct >= 50:
        rating_label = "HIGH DRIFT RISK"
        rating_color = "#f59e0b"
    else:
        rating_label = "CRITICAL NON-COMPLIANCE"
        rating_color = "#ef4444"

    # Compute high-risk policies & citation verification reliability across findings
    policy_conflict_counts: Dict[str, int] = {}
    verified_citations = 0
    unverified_citations = 0

    for r in rows:
        try:
            findings_list = json.loads(r["findings"]) if r["findings"] else []
        except Exception:
            findings_list = []

        for f in findings_list:
            if f.get("is_verified", True):
                verified_citations += 1
            else:
                unverified_citations += 1

            if r["status"] == "NON_COMPLIANT":
                doc = f.get("source_document")
                if doc and doc not in ("N/A", "Internal Policy Context", "None"):
                    policy_conflict_counts[doc] = policy_conflict_counts.get(doc, 0) + 1

    total_conflicts = sum(policy_conflict_counts.values())
    high_risk_policies = [
        {
            "policy": p,
            "conflicts": c,
            "risk_share_pct": round((c / total_conflicts) * 100, 1) if total_conflicts else 0.0,
        }
        for p, c in sorted(policy_conflict_counts.items(), key=lambda x: x[1], reverse=True)
    ]

    total_cit = verified_citations + unverified_citations
    ev_rate = round((verified_citations / total_cit) * 100, 1) if total_cit > 0 else 100.0
    recent_trend = [r["status"] for r in rows[:10]]

    return {
        "total_audits": total_audits,
        "compliant_count": compliant_count,
        "non_compliant_count": non_compliant_count,
        "insufficient_count": insufficient_count,
        "health_score_pct": health_score_pct,
        "rating_label": rating_label,
        "rating_color": rating_color,
        "high_risk_policies": high_risk_policies,
        "recent_trend": recent_trend,
        "evidence_verified_count": verified_citations,
        "evidence_unverified_count": unverified_citations,
        "evidence_verification_rate_pct": ev_rate,
    }


# --- Unified Reporting System (PDF / CSV / JSON across Single, Batch & Historical Scopes) ---

def is_certificate_eligible(record: Optional[Dict[str, Any]]) -> Tuple[bool, str]:
    """Validate whether an audit record is eligible for a formal single-audit PDF certificate/report.

    Incomplete, inconclusive, or failed/unparseable audits must not receive compliance certificates.
    """
    if not record:
        return False, "Audit record not found."
    status = str(record.get("status", "")).strip().upper()
    reason = str(record.get("reason", "")).lower()

    if "could not be parsed" in reason or "returned an empty response" in reason or "parse error" in reason:
        return False, "Cannot issue certificate: the underlying AI evaluation failed to produce valid output."
    if status not in ("COMPLIANT", "NON_COMPLIANT"):
        return False, f"Cannot issue certificate for incomplete or inconclusive audit status ({status or 'UNKNOWN'})."
    return True, "Eligible"


def _wrap_long_tokens(text: str, width: int = 60) -> str:
    """Insert break spaces into ultra-long unbroken tokens so ReportLab wraps table cells safely."""
    parts = []
    for token in text.split(" "):
        if len(token) > width:
            parts.extend(token[i:i + width] for i in range(0, len(token), width))
        else:
            parts.append(token)
    return " ".join(parts)


def _escape_pdf(text: Any, max_len: Optional[int] = None) -> str:
    """Strip invalid XML control characters, break long tokens, and escape entities for ReportLab."""
    if text is None:
        return "N/A"
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", str(text))
    if max_len and len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip() + "..."
    cleaned = _wrap_long_tokens(cleaned, width=60)
    return cleaned.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _build_pdf_styles() -> Dict[str, ParagraphStyle]:
    """Return shared ReportLab typography styles across all compliance PDF reports."""
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "PDFTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=17,
            textColor=colors.HexColor("#1F4D78"),
            alignment=0,
            spaceAfter=4,
        ),
        "meta": ParagraphStyle(
            "PDFMeta",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.8,
            textColor=colors.HexColor("#4B5563"),
            spaceAfter=6,
        ),
        "h2": ParagraphStyle(
            "PDFH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            textColor=colors.HexColor("#1F4D78"),
            spaceBefore=9,
            spaceAfter=4,
        ),
        "body": ParagraphStyle(
            "PDFBody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=12.8,
            spaceAfter=5,
        ),
        "quote": ParagraphStyle(
            "PDFQuote",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.8,
            leading=12,
            textColor=colors.HexColor("#374151"),
            leftIndent=14,
            spaceAfter=4,
        ),
        "badge": ParagraphStyle(
            "PDFBadge",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            alignment=1,
            textColor=colors.white,
        ),
        "cell": ParagraphStyle(
            "PDFCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8,
            leading=10.5,
        ),
        "cell_bold": ParagraphStyle(
            "PDFCellBold",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8,
            leading=10.5,
        ),
    }


def _create_pdf_doc(buffer: io.BytesIO) -> SimpleDocTemplate:
    """Instantiate standardized letter-size ReportLab document template."""
    return SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.5 * inch,
        leftMargin=0.5 * inch,
        topMargin=0.5 * inch,
        bottomMargin=0.5 * inch,
    )


def _resolve_export_records(
    records: Optional[List[Dict[str, Any]]] = None,
    audit_ids: Optional[List[int]] = None,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Resolve target audit records from explicit list, ID subset, or full audit log."""
    if records is not None:
        return records
    if audit_ids is not None:
        return get_audit_records_by_ids(audit_ids, db_path=db_path)
    return get_audit_records(limit=1000, db_path=db_path)


def _sanitize_csv_cell(val: Any) -> Any:
    """Prevent spreadsheet formula injection by escaping leading formula triggers."""
    if not isinstance(val, str) or not val:
        return val
    if val[0] in ("=", "+", "-", "@", "\t", "\r") or val.lstrip().startswith(("=", "+", "-", "@")):
        return f"'{val}"
    return val


def export_audits_csv(
    records: Optional[List[Dict[str, Any]]] = None,
    audit_ids: Optional[List[int]] = None,
    db_path: Optional[str] = None,
) -> str:
    """Generate CSV export of scoped (single, batch, filtered, or full) audit records."""
    target_records = _resolve_export_records(records=records, audit_ids=audit_ids, db_path=db_path)
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "Audit ID",
        "Timestamp",
        "Regulation Title",
        "Status",
        "Executive Summary",
        "Recommended Action",
        "Model Used",
        "Policy Sources Cited",
        "Verified Citations",
        "Unverified Citations",
        "Execution Time (s)",
    ])

    for r in target_records:
        sources_str = ", ".join(r.get("policy_sources", []))
        findings = r.get("findings", [])
        ver_c = sum(1 for f in findings if f.get("is_verified", True))
        unver_c = sum(1 for f in findings if not f.get("is_verified", True))
        writer.writerow([
            r.get("id", ""),
            _sanitize_csv_cell(r.get("timestamp", "")),
            _sanitize_csv_cell(r.get("regulation_title", "")),
            _sanitize_csv_cell(r.get("status", "")),
            _sanitize_csv_cell(r.get("reason", "")),
            _sanitize_csv_cell(r.get("recommended_action", "")),
            _sanitize_csv_cell(r.get("model_used", "")),
            _sanitize_csv_cell(sources_str),
            ver_c,
            unver_c,
            r.get("execution_time_seconds", 0.0),
        ])

    return output.getvalue()


def export_audits_json(
    records: Optional[List[Dict[str, Any]]] = None,
    audit_ids: Optional[List[int]] = None,
    db_path: Optional[str] = None,
) -> str:
    """Generate pretty-printed JSON export of scoped audit records."""
    target_records = _resolve_export_records(records=records, audit_ids=audit_ids, db_path=db_path)
    return json.dumps(target_records, indent=2, ensure_ascii=False)


def export_single_audit_pdf(audit_id: int, db_path: Optional[str] = None) -> bytes:
    """Generate a formal PDF Compliance Certificate (COMPLIANT) or Non-Compliance Report (NON_COMPLIANT)."""
    record = get_audit_by_id(audit_id, db_path=db_path)
    if not record:
        raise ValueError(f"Audit record #{audit_id} not found.")

    eligible, reason_msg = is_certificate_eligible(record)
    if not eligible:
        raise ValueError(reason_msg)

    buffer = io.BytesIO()
    doc = _create_pdf_doc(buffer)
    st_map = _build_pdf_styles()

    status = record.get("status", "INSUFFICIENT_EVIDENCE")
    if status == "COMPLIANT":
        doc_subtitle = f"Official Statutory Compliance Certificate &bull; Record #{record['id']}"
        banner_bg = colors.HexColor("#10B981")
        status_text = "VERDICT: COMPLIANT (PASS)"
    else:
        doc_subtitle = f"Statutory Non-Compliance Discrepancy Report &bull; Record #{record['id']}"
        banner_bg = colors.HexColor("#EF4444")
        status_text = "VERDICT: NON-COMPLIANT (DISCREPANCY DETECTED)"

    story = [
        Paragraph("AI Compliance &amp; Policy Drift Monitor", st_map["title"]),
        Paragraph(doc_subtitle, st_map["meta"]),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#E5E7EB"), spaceBefore=0, spaceAfter=8),
    ]

    banner_table = Table([[Paragraph(status_text, st_map["badge"])]], colWidths=[7.5 * inch])
    banner_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), banner_bg),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]))
    story.extend([banner_table, Spacer(1, 10)])

    meta_data = [
        [
            Paragraph("<b>Timestamp:</b> " + _escape_pdf(record.get("timestamp")), st_map["body"]),
            Paragraph("<b>Model Used:</b> " + _escape_pdf(record.get("model_used")), st_map["body"]),
        ],
        [
            Paragraph("<b>Policy Scope:</b> " + _escape_pdf(", ".join(record.get("policy_sources", [])) or "All Indexed Policies", max_len=140), st_map["body"]),
            Paragraph("<b>Latency / Chunks:</b> " + f"{record.get('execution_time_seconds', 0.0)}s / {record.get('chunks_retrieved', 0)} chunks", st_map["body"]),
        ],
    ]
    meta_table = Table(meta_data, colWidths=[3.75 * inch, 3.75 * inch])
    meta_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F9FAFB")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.extend([meta_table, Spacer(1, 8)])

    story.append(Paragraph("1. Evaluated Statutory Regulation", st_map["h2"]))
    story.append(Paragraph(f"<b>Title:</b> {_escape_pdf(record.get('regulation_title'), max_len=240)}", st_map["body"]))
    reg_raw = str(record.get("regulation_text") or "").strip()
    reg_capped = reg_raw[:4000] + ("\n[... regulation text truncated for certificate layout ...]" if len(reg_raw) > 4000 else "")
    story.append(Paragraph("<b>Provision Text:</b>", st_map["body"]))
    for seg in reg_capped.splitlines() or ["N/A"]:
        if seg.strip():
            story.append(Paragraph(_escape_pdf(seg, max_len=1200), st_map["quote"]))
    story.append(Spacer(1, 6))

    story.append(Paragraph("2. Executive Legal Summary", st_map["h2"]))
    story.append(Paragraph(_escape_pdf(record.get("reason"), max_len=1500), st_map["body"]))
    story.append(Spacer(1, 6))

    story.append(Paragraph("3. Evidence-Verified Discrepancies &amp; Citations", st_map["h2"]))
    findings = record.get("findings", [])
    if not findings:
        story.append(Paragraph("No individual discrepancy citations identified.", st_map["body"]))
    else:
        for idx, f in enumerate(findings):
            prov = _escape_pdf(f.get("regulatory_provision", "Provision"), max_len=200)
            doc_name = _escape_pdf(f.get("source_document", "Policy Context"), max_len=120)
            pg_num = f.get("page_number")
            pg_txt = f", Page {int(pg_num)}" if pg_num else ""
            quote = _escape_pdf(f.get("exact_quotation", "None"), max_len=800)
            disc = _escape_pdf(f.get("discrepancy", "N/A"), max_len=800)
            c_status = str(f.get("clause_status") or record.get("status") or "").upper()
            c_color = "#10B981" if c_status == "COMPLIANT" else ("#EF4444" if c_status == "NON_COMPLIANT" else "#F59E0B")
            c_badge = f"<font color='{c_color}'>[{_escape_pdf(c_status or 'UNKNOWN', max_len=32)}]</font>"
            is_ver = f.get("is_verified", True)
            ver_badge = "<font color='#10B981'>[VERIFIED]</font>" if is_ver else "<font color='#EF4444'>[UNVERIFIED CITATION]</font>"
            story.append(Paragraph(f"<b>Finding #{idx+1}: {prov}</b> [Document: <i>{doc_name}{pg_txt}</i>] {c_badge} {ver_badge}", st_map["body"]))
            if quote and quote.lower() not in ("none", "n/a"):
                story.append(Paragraph(f"Flagged Text: &ldquo;{quote}&rdquo;", st_map["quote"]))
            story.append(Paragraph(f"Discrepancy: {disc}", st_map["body"]))
            f_act = str(f.get("recommended_action") or "").strip()
            if c_status == "NON_COMPLIANT" and f_act and f_act.lower() not in ("none", "n/a"):
                story.append(Paragraph(f"Clause Action: {_escape_pdf(f_act, max_len=500)}", st_map["body"]))
            story.append(Spacer(1, 4))

    story.append(Paragraph("4. Recommended Remediation Prescription", st_map["h2"]))
    story.append(Paragraph(_escape_pdf(record.get("recommended_action") or "No remediation required.", max_len=1200), st_map["body"]))
    story.append(Spacer(1, 10))

    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#E5E7EB"), spaceBefore=4, spaceAfter=4))
    story.append(Paragraph("Legal Notice: Generated by the offline AI Compliance &amp; Policy Drift Monitor. Review with qualified legal counsel prior to statutory filings.", st_map["meta"]))

    doc.build(story)
    return buffer.getvalue()


def export_audits_pdf(
    records: Optional[List[Dict[str, Any]]] = None,
    audit_ids: Optional[List[int]] = None,
    report_title: Optional[str] = None,
    db_path: Optional[str] = None,
) -> bytes:
    """Generate a consolidated PDF compliance report across batch, filtered, or historical records."""
    target_records = _resolve_export_records(records=records, audit_ids=audit_ids, db_path=db_path)
    stats = calculate_health_score(db_path=db_path)

    buffer = io.BytesIO()
    doc = _create_pdf_doc(buffer)
    st_map = _build_pdf_styles()
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    subtitle = _escape_pdf(report_title or "Comprehensive Compliance Audit Log & Executive Posture Report")

    story = [
        Paragraph("AI Compliance &amp; Policy Drift Monitor", st_map["title"]),
        Paragraph(f"{subtitle} &bull; Generated: {now_str}", st_map["meta"]),
        HRFlowable(width="100%", thickness=1, color=colors.HexColor("#E5E7EB"), spaceBefore=0, spaceAfter=8),
        Paragraph("1. Executive Compliance Health Score", st_map["h2"]),
    ]

    kpi_data = [
        [
            Paragraph("<b>Overall Score</b>", st_map["cell_bold"]),
            Paragraph("<b>Total Audits</b>", st_map["cell_bold"]),
            Paragraph("<b>Compliant</b>", st_map["cell_bold"]),
            Paragraph("<b>Violations</b>", st_map["cell_bold"]),
            Paragraph("<b>Citation Verification</b>", st_map["cell_bold"]),
        ],
        [
            Paragraph(f"<font size=12 color='{stats['rating_color']}'><b>{stats['health_score_pct']}%</b></font><br/>{stats['rating_label']}", st_map["cell"]),
            Paragraph(str(stats["total_audits"]), st_map["cell"]),
            Paragraph(str(stats["compliant_count"]), st_map["cell"]),
            Paragraph(str(stats["non_compliant_count"]), st_map["cell"]),
            Paragraph(f"<b>{stats['evidence_verification_rate_pct']}%</b><br/>({stats['evidence_verified_count']} verified)", st_map["cell"]),
        ]
    ]
    kpi_table = Table(kpi_data, colWidths=[2.1 * inch, 1.15 * inch, 1.15 * inch, 1.25 * inch, 1.85 * inch])
    kpi_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F3F4F6")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D1D5DB")),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.extend([kpi_table, Spacer(1, 10)])

    high_risk = stats.get("high_risk_policies", [])
    if high_risk:
        story.append(Paragraph("High-Risk Internal Policies with Active Statutory Conflicts:", st_map["h2"]))
        hr_data = [[Paragraph("<b>Internal Document</b>", st_map["cell_bold"]), Paragraph("<b>Conflicts (Share)</b>", st_map["cell_bold"]), Paragraph("<b>Action Required</b>", st_map["cell_bold"])]]
        for p in high_risk[:5]:
            hr_data.append([
                Paragraph(_escape_pdf(p["policy"]), st_map["cell"]),
                Paragraph(f"<font color='red'><b>{p['conflicts']} ({p.get('risk_share_pct', 0)}%)</b></font>", st_map["cell"]),
                Paragraph("Amend policy clauses to align with statutory mandates", st_map["cell"]),
            ])
        hr_table = Table(hr_data, colWidths=[2.5 * inch, 1.6 * inch, 3.4 * inch])
        hr_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#FEE2E2")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#FECACA")),
            ("TOPPADDING", (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.extend([hr_table, Spacer(1, 10)])

    story.append(Paragraph(f"2. Audit Log Records ({len(target_records)} record(s) included)", st_map["h2"]))
    log_data = [[
        Paragraph("<b>#</b>", st_map["cell_bold"]),
        Paragraph("<b>Timestamp</b>", st_map["cell_bold"]),
        Paragraph("<b>Regulation Title</b>", st_map["cell_bold"]),
        Paragraph("<b>Verdict</b>", st_map["cell_bold"]),
        Paragraph("<b>Executive Summary &amp; Remediation</b>", st_map["cell_bold"]),
    ]]

    for r in target_records:
        status_color = "#10B981" if r["status"] == "COMPLIANT" else ("#EF4444" if r["status"] == "NON_COMPLIANT" else "#F59E0B")
        summary_text = f"<b>Reason:</b> {_escape_pdf(r.get('reason'), max_len=360)}"
        if r.get("recommended_action"):
            summary_text += f"<br/><b>Action:</b> {_escape_pdf(r.get('recommended_action'), max_len=240)}"

        log_data.append([
            Paragraph(str(r["id"]), st_map["cell"]),
            Paragraph(_escape_pdf(r["timestamp"]), st_map["cell"]),
            Paragraph(_escape_pdf(r.get("regulation_title") or "Regulation", max_len=140), st_map["cell"]),
            Paragraph(f"<font color='{status_color}'><b>{r['status']}</b></font>", st_map["cell"]),
            Paragraph(summary_text, st_map["cell"]),
        ])

    log_table = Table(log_data, colWidths=[0.4 * inch, 1.2 * inch, 2.0 * inch, 1.3 * inch, 2.6 * inch], repeatRows=1)
    log_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F3F4F6")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E5E7EB")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.extend([log_table, Spacer(1, 10)])

    story.append(HRFlowable(width="100%", thickness=0.5, color=colors.HexColor("#E5E7EB"), spaceBefore=4, spaceAfter=4))
    story.append(Paragraph("AI Compliance &amp; Policy Drift Monitor &bull; Offline Architecture (Ollama + Local Qdrant) &bull; MDC-AI-301", st_map["meta"]))

    doc.build(story)
    return buffer.getvalue()


def generate_report(
    export_format: str = "pdf",
    scope: str = "history",
    audit_id: Optional[int] = None,
    audit_ids: Optional[List[int]] = None,
    records: Optional[List[Dict[str, Any]]] = None,
    report_title: Optional[str] = None,
    db_path: Optional[str] = None,
) -> bytes | str:
    """Unified report generator dispatching PDF, CSV, or JSON for single, batch, or historical scopes."""
    fmt = export_format.strip().lower()
    sc = scope.strip().lower()

    if sc == "single":
        if audit_id is None:
            raise ValueError("audit_id is required when scope='single'.")
        if fmt == "pdf":
            return export_single_audit_pdf(audit_id, db_path=db_path)
        rec = get_audit_by_id(audit_id, db_path=db_path)
        if not rec:
            raise ValueError(f"Audit record #{audit_id} not found.")
        if fmt == "csv":
            return export_audits_csv(records=[rec], db_path=db_path)
        if fmt == "json":
            return export_audits_json(records=[rec], db_path=db_path)
        raise ValueError(f"Unsupported export format: {export_format}")

    if fmt == "pdf":
        return export_audits_pdf(
            records=records,
            audit_ids=audit_ids,
            report_title=report_title,
            db_path=db_path,
        )
    if fmt == "csv":
        return export_audits_csv(records=records, audit_ids=audit_ids, db_path=db_path)
    if fmt == "json":
        return export_audits_json(records=records, audit_ids=audit_ids, db_path=db_path)
    raise ValueError(f"Unsupported export format: {export_format}")


def seed_mock_history_if_empty(db_path: Optional[str] = None):
    """Seed sample audit results if the database is newly initialized."""
    init_audit_db(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) as cnt FROM audit_history")
        row = cursor.fetchone()
        if row and row["cnt"] > 0:
            return  # Already has records

    # Seed 3 realistic audits matching verbatim text inside ./policies/
    sample_1 = {
        "regulation_title": "Digital Privacy Act of 2026 - Right to Be Forgotten",
        "regulation_text": "Section 4.1: Right to Be Forgotten\nAll businesses operating within this jurisdiction must completely and permanently delete all personal data of a user within 30 calendar days of receiving a deletion request or account closure.",
        "status": "NON_COMPLIANT",
        "reason": "Internal Data Retention Policy deletes post-termination Customer PII within 90 days of account closure and allows 30 business days for erasure requests, conflicting with a 30-calendar-day mandate.",
        "findings": [
            {
                "source_document": "POL-001-data-retention.txt",
                "exact_quotation": "Customer PII (names, emails, billing addresses) shall be deleted within 90 days of account closure.",
                "regulatory_provision": "Section 4.1: Right to Be Forgotten",
                "discrepancy": "Policy allows up to 90 days post-account-closure instead of permanent deletion within 30 calendar days.",
                "recommended_action": "Amend Section 2.1 deletion workflow to purge PII within 30 calendar days.",
                "confidence_assessment": "High certainty based on explicit policy text.",
                "is_verified": True,
                "verification_level": "VERIFIED",
                "verification_note": "Verified verbatim in POL-001-data-retention.txt"
            }
        ],
        "recommended_action": "Update Sections 2.1 and 3.1 of POL-001-data-retention.txt to enforce 30-calendar-day permanent erasure.",
        "model_used": "qwen3:8b",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "vector_dim": 384,
        "chunks_retrieved": 6,
        "execution_time_seconds": 3.84,
    }

    sample_2 = {
        "regulation_title": "EU AI Transparency Act 2025 - Algorithmic Bias Audits",
        "regulation_text": "Article 14: Automated Decision-Making Systems\nOrganizations deploying high-impact AI models must conduct bias assessments and monitor fairness metrics periodically.",
        "status": "COMPLIANT",
        "reason": "Internal policy POL-002-ai-systems.txt mandates documented bias assessments and quarterly performance & fairness monitoring.",
        "findings": [
            {
                "source_document": "POL-002-ai-systems.txt",
                "exact_quotation": "All production AI models are subject to performance monitoring on a quarterly basis. Metrics include accuracy, fairness indicators, and data drift scores.",
                "regulatory_provision": "Article 14: Model Governance & Transparency",
                "discrepancy": "None. Internal policy establishes compliant algorithmic oversight protocols.",
                "recommended_action": "Continue scheduled quarterly audits and document review cycles.",
                "confidence_assessment": "High",
                "is_verified": True,
                "verification_level": "VERIFIED",
                "verification_note": "Verified verbatim in POL-002-ai-systems.txt"
            }
        ],
        "recommended_action": "Maintain existing governance cadence and ensure model registry stays synchronized.",
        "model_used": "qwen3:8b",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "vector_dim": 384,
        "chunks_retrieved": 6,
        "execution_time_seconds": 4.12,
    }

    sample_3 = {
        "regulation_title": "SOC 2 / ISO 27001 Vendor Access Standard",
        "regulation_text": "Control CC6.1: Third-Party Access Security\nAll third-party vendors accessing corporate infrastructure must enforce multi-factor authentication (MFA) and hold SOC 2 Type II or ISO 27001 certification.",
        "status": "COMPLIANT",
        "reason": "Vendor security policy POL-003-vendor-security.txt enforces mandatory MFA for all system access and SOC 2 Type II / ISO 27001 certification.",
        "findings": [
            {
                "source_document": "POL-003-vendor-security.txt",
                "exact_quotation": "Vendors must use multi-factor authentication (MFA) for all access to Company systems.",
                "regulatory_provision": "Control CC6.1: Multi-Factor Authentication",
                "discrepancy": "None. Policy explicitly mandates MFA for vendor access.",
                "recommended_action": "Conduct scheduled annual SOC 2 vendor questionnaire review.",
                "confidence_assessment": "High",
                "is_verified": True,
                "verification_level": "VERIFIED",
                "verification_note": "Verified verbatim in POL-003-vendor-security.txt"
            }
        ],
        "recommended_action": "Maintain vendor tiering matrix and enforce annual MFA audit verification.",
        "model_used": "qwen3:8b",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "vector_dim": 384,
        "chunks_retrieved": 6,
        "execution_time_seconds": 3.45,
    }

    for s in [sample_1, sample_2, sample_3]:
        save_audit_record(
            regulation_text=s["regulation_text"],
            status=s["status"],
            reason=s["reason"],
            findings=s["findings"],
            recommended_action=s["recommended_action"],
            regulation_title=s["regulation_title"],
            model_used=s["model_used"],
            embedding_model=s["embedding_model"],
            vector_dim=s["vector_dim"],
            chunks_retrieved=s["chunks_retrieved"],
            execution_time_seconds=s["execution_time_seconds"],
            db_path=db_path,
        )
