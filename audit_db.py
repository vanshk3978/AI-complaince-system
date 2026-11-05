"""Audit History & Compliance Analytics Database Module.

Provides SQLite persistence, filtering, statistical aggregations, and export
capabilities for compliance audit records across the application lifecycle.
"""

import os
import json
import sqlite3
import csv
import io
from datetime import datetime
from contextlib import contextmanager
from typing import Optional, List, Dict, Any, Tuple, Generator

DEFAULT_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audit_history.db")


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
    """Initialize the audit history database schema and indexes."""
    path = db_path or DEFAULT_DB_PATH
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with get_db_connection(path) as conn:
        cursor = conn.cursor()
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

        results = []
        for r in rows:
            d = dict(r)
            try:
                d["findings"] = json.loads(d["findings"]) if d["findings"] else []
            except Exception:
                d["findings"] = []
            try:
                d["policy_sources"] = json.loads(d["policy_sources"]) if d["policy_sources"] else []
            except Exception:
                d["policy_sources"] = []
            results.append(d)

        return results


def get_audit_by_id(audit_id: int, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Fetch a single audit record by its primary key ID."""
    init_audit_db(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM audit_history WHERE id = ?", (audit_id,))
        row = cursor.fetchone()
        if not row:
            return None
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
    """Calculate aggregate compliance health score, risk ratings, and metrics."""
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
        }

    compliant_count = sum(1 for r in rows if r["status"] == "COMPLIANT")
    non_compliant_count = sum(1 for r in rows if r["status"] == "NON_COMPLIANT")
    insufficient_count = sum(1 for r in rows if r["status"] == "INSUFFICIENT_EVIDENCE")

    evaluated = compliant_count + non_compliant_count
    if evaluated > 0:
        health_score_pct = round((compliant_count / evaluated) * 100, 1)
    else:
        health_score_pct = 50.0  # Inconclusive fallback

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

    # Compute high-risk policies by parsing conflicting findings
    policy_conflict_counts: Dict[str, int] = {}
    for r in rows:
        if r["status"] == "NON_COMPLIANT":
            try:
                findings_list = json.loads(r["findings"]) if r["findings"] else []
                for f in findings_list:
                    doc = f.get("source_document")
                    if doc and doc not in ("N/A", "Internal Policy Context", "None"):
                        policy_conflict_counts[doc] = policy_conflict_counts.get(doc, 0) + 1
            except Exception:
                pass

    high_risk_policies = [
        {"policy": p, "conflicts": c}
        for p, c in sorted(policy_conflict_counts.items(), key=lambda x: x[1], reverse=True)
    ]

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
    }


def export_audits_csv(db_path: Optional[str] = None) -> str:
    """Generate CSV string of all audit history records."""
    records = get_audit_records(limit=1000, db_path=db_path)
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
        "Execution Time (s)",
    ])

    for r in records:
        sources_str = ", ".join(r.get("policy_sources", []))
        writer.writerow([
            r["id"],
            r["timestamp"],
            r["regulation_title"],
            r["status"],
            r["reason"],
            r["recommended_action"],
            r["model_used"],
            sources_str,
            r["execution_time_seconds"],
        ])

    return output.getvalue()


def export_audits_json(db_path: Optional[str] = None) -> str:
    """Generate pretty-printed JSON export of all audit history records."""
    records = get_audit_records(limit=1000, db_path=db_path)
    return json.dumps(records, indent=2, ensure_ascii=False)


def seed_mock_history_if_empty(db_path: Optional[str] = None):
    """Seed sample audit results if the database is newly initialized."""
    init_audit_db(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) as cnt FROM audit_history")
        row = cursor.fetchone()
        if row and row["cnt"] > 0:
            return  # Already has records

    # Seed 3 realistic audits matching the pre-loaded policies
    sample_1 = {
        "regulation_title": "Digital Privacy Act of 2026 - Right to Be Forgotten",
        "regulation_text": "Section 4.1: Right to Be Forgotten\nAll businesses operating within this jurisdiction must completely and permanently delete all personal data of a user within 30 days of receiving a deletion request.",
        "status": "NON_COMPLIANT",
        "reason": "Internal Data Retention Policy soft-deletes and archives user personal data for 12 months, in direct conflict with the 30-day permanent deletion mandate.",
        "findings": [
            {
                "source_document": "POL-001-data-retention.txt",
                "exact_quotation": "data will be soft-deleted and archived for 12 months in our secondary database backup before permanent purging",
                "regulatory_provision": "Section 4.1: Right to Be Forgotten",
                "discrepancy": "Policy specifies a 12-month archive retention period instead of the legally required 30-day permanent destruction.",
                "recommended_action": "Amend data deletion workflow to trigger cryptographic erasure or permanent purge within 30 calendar days.",
                "confidence_assessment": "High certainty based on explicit policy text.",
                "is_verified": True,
                "verification_note": "Verified verbatim in POL-001-data-retention.txt"
            }
        ],
        "recommended_action": "Update Section 2 of POL-001-data-retention.txt and configure automated DB purge scripts to run within 30 days.",
        "model_used": "qwen3:1.7b",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "vector_dim": 384,
        "chunks_retrieved": 2,
        "execution_time_seconds": 3.84,
    }

    sample_2 = {
        "regulation_title": "EU AI Transparency Act 2025 - Algorithmic Bias Audits",
        "regulation_text": "Article 14: Automated Decision-Making Systems\nOrganizations deploying high-impact AI models must conduct bias assessments and maintain transparent model cards and decision logs.",
        "status": "COMPLIANT",
        "reason": "Internal policy POL-002-ai-systems.txt mandates quarterly bias evaluations, model risk classification, and governance oversight, satisfying Article 14 requirements.",
        "findings": [
            {
                "source_document": "POL-002-ai-systems.txt",
                "exact_quotation": "All production machine learning pipelines undergo quarterly fairness testing and retain audit logging of model decisions.",
                "regulatory_provision": "Article 14: Model Governance & Transparency",
                "discrepancy": "None. Internal policy establishes compliant algorithmic oversight protocols.",
                "recommended_action": "Continue scheduled quarterly audits and document review cycles.",
                "confidence_assessment": "High",
                "is_verified": True,
                "verification_note": "Verified in POL-002-ai-systems.txt"
            }
        ],
        "recommended_action": "Maintain existing governance cadence and ensure model registry stays synchronized.",
        "model_used": "qwen3:1.7b",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "vector_dim": 384,
        "chunks_retrieved": 2,
        "execution_time_seconds": 4.12,
    }

    sample_3 = {
        "regulation_title": "SOC 2 / ISO 27001 Vendor Access Standard",
        "regulation_text": "Control CC6.1: Third-Party Access Security\nAll third-party vendors accessing corporate infrastructure must enforce multi-factor authentication (MFA) and undergo annual security reassessments.",
        "status": "COMPLIANT",
        "reason": "Vendor security policy POL-003-vendor-security.txt enforces mandatory hardware or app-based MFA and annual vendor compliance recertification.",
        "findings": [
            {
                "source_document": "POL-003-vendor-security.txt",
                "exact_quotation": "All external suppliers and contractors require mandatory multi-factor authentication before network perimeter access is granted.",
                "regulatory_provision": "Control CC6.1: Multi-Factor Authentication",
                "discrepancy": "None. Policy explicitly mandates MFA for all supplier accounts.",
                "recommended_action": "Conduct scheduled annual SOC 2 vendor questionnaire review.",
                "confidence_assessment": "High",
                "is_verified": True,
                "verification_note": "Verified in POL-003-vendor-security.txt"
            }
        ],
        "recommended_action": "Maintain vendor tiering matrix and enforce annual MFA audit verification.",
        "model_used": "qwen3:1.7b",
        "embedding_model": "BAAI/bge-small-en-v1.5",
        "vector_dim": 384,
        "chunks_retrieved": 2,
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
