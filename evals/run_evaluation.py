"""Isolated Phase A / Phase D Evaluation Harness for AI Compliance & Policy Drift Monitor.

Measures without mutating production databases (./audit_history.db, ./qdrant_db, ./policies):
1. RAG Precision@K, Recall@K, MRR, and effective context-budget recall
2. LLM verdict correctness, groundedness, false positives/negatives, consistency
3. JSON parsing success rate & Ollama finish reasons
4. Citation source attribution, verbatim/topical support, and PDF page-number accuracy
5. Policy drift detection Precision, Recall, and F1 (benchmark drift + policy-version clause diff)
6. End-to-end latency breakdown (ingestion, retrieval, LLM, verification, report generation)
7. Token consumption (embedding inputs via tiktoken + live Ollama prompt_eval_count / eval_count)
8. Process RSS memory & tracemalloc peak allocations
"""

import argparse
import json
import math
import os
import re
import shutil
import statistics
import sys
import tempfile
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import qdrant_client
import tiktoken
import win32api
import win32process
from llama_index.core import Settings, VectorStoreIndex
from llama_index.core.schema import MetadataMode
from llama_index.vector_stores.qdrant import QdrantVectorStore
from reportlab.pdfgen import canvas

# Mirror exact application entrypoint import order deliberately for baseline fidelity
import compliance_core
import audit_db
import ai_studio_code


ENC = tiktoken.get_encoding("cl100k_base")


def get_process_memory_mb() -> Tuple[float, float]:
    """Return current and peak Working Set RSS memory (MB) via pywin32."""
    proc = win32api.GetCurrentProcess()
    info = win32process.GetProcessMemoryInfo(proc)
    return (
        round(info["WorkingSetSize"] / (1024 * 1024), 2),
        round(info["PeakWorkingSetSize"] / (1024 * 1024), 2),
    )


def _norm_ws(text: str) -> str:
    return " ".join(str(text).lower().split())


def count_tokens(text: str) -> int:
    return len(ENC.encode(str(text or "")))


# --- Ground Truth Datasets (Manually Verified Against Actual ./policies/*.txt) ---

RAG_QUERIES_REAL: List[Dict[str, Any]] = [
    {
        "id": "Q01",
        "query": "All customer PII and personal data must be permanently erased within 30 calendar days of deletion or account closure.",
        "relevant_anchors": [
            {"file": "POL-001-data-retention.txt", "phrase": "deleted within 90 days of account closure"},
        ],
    },
    {
        "id": "Q02",
        "query": "Customer PII at rest must be encrypted using strong AES-256 encryption cipher standard.",
        "relevant_anchors": [
            {"file": "POL-001-data-retention.txt", "phrase": "AES-128 encryption standard"},
        ],
    },
    {
        "id": "Q03",
        "query": "Retention period required for application access logs and security incident logs.",
        "relevant_anchors": [
            {"file": "POL-001-data-retention.txt", "phrase": "Security incident logs: Retained for 3 years"},
        ],
    },
    {
        "id": "Q04",
        "query": "Personal data breach notification timeline for notifying the Data Protection Officer and regulatory authorities.",
        "relevant_anchors": [
            {"file": "POL-001-data-retention.txt", "phrase": "Data Protection Officer (DPO)"},
        ],
    },
    {
        "id": "Q05",
        "query": "High-risk automated decision systems require an algorithmic impact assessment and human review process.",
        "relevant_anchors": [
            {"file": "POL-002-ai-systems.txt", "phrase": "algorithmic impact assessment (AIA)"},
        ],
    },
    {
        "id": "Q06",
        "query": "Customer data used to train or fine-tune internal AI models requires explicit opt-in consent.",
        "relevant_anchors": [
            {"file": "POL-002-ai-systems.txt", "phrase": "requires explicit opt-in consent"},
        ],
    },
    {
        "id": "Q07",
        "query": "Timeline to take production AI models offline when fairness metrics degrade by more than 10 percent.",
        "relevant_anchors": [
            {"file": "POL-002-ai-systems.txt", "phrase": "fairness metric degrades by more than 10%"},
        ],
    },
    {
        "id": "Q08",
        "query": "Contracts with third-party AI vendors must forbid vendor model training on customer data.",
        "relevant_anchors": [
            {"file": "POL-002-ai-systems.txt", "phrase": "prohibiting the vendor from training on Acme Corp"},
        ],
    },
    {
        "id": "Q09",
        "query": "Third-party suppliers and Tier 1 vendors must enforce multi-factor authentication and hold SOC 2 Type II or ISO 27001 certification.",
        "relevant_anchors": [
            {"file": "POL-003-vendor-security.txt", "phrase": "SOC 2 Type II report"},
            {"file": "POL-003-vendor-security.txt", "phrase": "multi-factor authentication (MFA)"},
        ],
    },
    {
        "id": "Q10",
        "query": "Vendor offboarding timeline for revoking network access and obtaining written deletion certification.",
        "relevant_anchors": [
            {"file": "POL-003-vendor-security.txt", "phrase": "revoked within 24 hours"},
        ],
    },
    {
        "id": "Q11",
        "query": "Cross-policy breach notification requirements for internal company DPO discovery versus vendor contract incident reporting.",
        "relevant_anchors": [
            {"file": "POL-001-data-retention.txt", "phrase": "Data Protection Officer (DPO)"},
            {"file": "POL-003-vendor-security.txt", "phrase": "within 48 hours of discovery"},
        ],
    },
]

LLM_AUDIT_CASES_REAL: List[Dict[str, Any]] = [
    {
        "id": "E01",
        "title": "Crypto Standard Act - AES-256 Mandate",
        "text": "Cryptographic Standard Directive 2026: All customer personal identifiable information (PII) stored at rest must be encrypted using AES-256 or stronger. Encryption using AES-128 is prohibited.",
        "expected_status": "NON_COMPLIANT",
        "expected_doc": "POL-001-data-retention.txt",
        "topical_terms": ["aes-128", "encrypted", "4.1"],
        "category": "conflict",
    },
    {
        "id": "E02",
        "title": "Audit Logging Mandate - 36m Access & 7y Security",
        "text": "Enterprise Telemetry Act 2026: Application access logs must be retained for a minimum of 36 months (3 years) and security incident logs must be retained for at least 7 years.",
        "expected_status": "NON_COMPLIANT",
        "expected_doc": "POL-001-data-retention.txt",
        "topical_terms": ["12 months", "3 years", "access logs", "incident logs"],
        "category": "conflict",
    },
    {
        "id": "E03",
        "title": "AI Fairness Shutdown 24-Hour Rule",
        "text": "AI Safety Emergency Rule 2026: If any production machine learning model exhibits fairness metric degradation exceeding 10%, it must be taken offline within 24 hours.",
        "expected_status": "NON_COMPLIANT",
        "expected_doc": "POL-002-ai-systems.txt",
        "topical_terms": ["14 days", "10%", "fairness", "offline"],
        "category": "conflict",
    },
    {
        "id": "E04",
        "title": "Vendor 12-Hour Breach Reporting Mandate",
        "text": "Supply Chain Incident Directive 2026: All third-party vendor contracts must require vendors to notify the company of any data breach within 12 hours of discovery.",
        "expected_status": "NON_COMPLIANT",
        "expected_doc": "POL-003-vendor-security.txt",
        "topical_terms": ["48 hours", "breach", "notification", "discovery"],
        "category": "conflict",
    },
    {
        "id": "E05",
        "title": "NIST CSF 2.0 - Vendor MFA & SOC 2 / ISO 27001",
        "text": "Vendor Security Standard: Third-party vendors handling sensitive data must present a current SOC 2 Type II or ISO 27001 certification, and all vendors accessing company systems must enforce multi-factor authentication (MFA).",
        "expected_status": "COMPLIANT",
        "expected_doc": "POL-003-vendor-security.txt",
        "topical_terms": ["mfa", "multi-factor", "soc 2", "iso 27001"],
        "category": "compliant",
    },
    {
        "id": "E06",
        "title": "AI Training Opt-In Consent & Vendor DPA Act",
        "text": "Data & AI Governance Directive: Using customer data to train internal AI models requires explicit opt-in consent, and third-party AI vendor contracts must include a DPA prohibiting training on company customer data.",
        "expected_status": "COMPLIANT",
        "expected_doc": "POL-002-ai-systems.txt",
        "topical_terms": ["opt-in", "consent", "dpa", "prohibiting"],
        "category": "compliant",
    },
    {
        "id": "E07",
        "title": "Vendor Offboarding 24h Access Revocation Standard",
        "text": "Supplier Offboarding Standard: Upon contract termination, all third-party vendor system access must be revoked within 24 hours, and the vendor must submit written certification of data deletion within 30 days.",
        "expected_status": "COMPLIANT",
        "expected_doc": "POL-003-vendor-security.txt",
        "topical_terms": ["24 hours", "30 days", "revoked", "certification"],
        "category": "compliant",
    },
    {
        "id": "E08",
        "title": "Maritime Ballast & Sulphur Exhaust Inspection Code",
        "text": "Maritime Environmental Act 2026: Cargo vessels over 5,000 gross tonnage must submit daily sulphur-oxide exhaust logs and ballast-water salinity inspections to port authorities.",
        "expected_status": "INSUFFICIENT_EVIDENCE",
        "expected_doc": None,
        "topical_terms": [],
        "category": "missing",
    },
    {
        "id": "E09",
        "title": "Nuclear Radiology Dosimetry & IAEA Form R-9",
        "text": "Diagnostic Radiation Safety Code: Clinical nuclear laboratories must calibrate wearable radiation dosimeter badges weekly and file Form R-9 shielding records for 30 years.",
        "expected_status": "INSUFFICIENT_EVIDENCE",
        "expected_doc": None,
        "topical_terms": [],
        "category": "missing",
    },
    {
        "id": "E10",
        "title": "Digital Privacy Act 2026 - Omnibus 2-Clause Audit",
        "text": compliance_core.REGULATORY_BENCHMARKS["digital_privacy_2026"]["clauses"][0]["text"]
        + "\n\n"
        + compliance_core.REGULATORY_BENCHMARKS["digital_privacy_2026"]["clauses"][1]["text"],
        "expected_status": "NON_COMPLIANT",
        "expected_doc": "POL-001-data-retention.txt",
        "topical_terms": ["30 business days", "90 days", "erasure", "deleted"],
        "category": "multi_clause",
    },
]

# Track 2: Isolated 3-Page Test PDF Rules & Queries (never written to ./policies)
PDF_PAGES_CONTENT = [
    (
        "POL-004 Enterprise Cloud Cryptography & Infrastructure Policy - Section 1: Zero-Trust Remote Access.\n"
        "1.1 Employees connecting via corporate VPN must re-authenticate after 60 minutes of idle session inactivity.\n"
        "1.2 Split-tunneling on corporate-managed laptops is permitted for approved SaaS telemetry domains."
    ),
    (
        "POL-004 Enterprise Cloud Cryptography & Infrastructure Policy - Section 2: Cloud KMS Key Management.\n"
        "2.1 All production Cloud KMS master keys are rotated automatically every 90 days.\n"
        "2.2 Hardware security modules (HSM) comply with FIPS 140-3 Level 3 validation."
    ),
    (
        "POL-004 Enterprise Cloud Cryptography & Infrastructure Policy - Section 3: Ransomware Containment & Recovery.\n"
        "3.1 Critical production workloads maintain a Recovery Time Objective (RTO) of 24 hours following a ransomware event.\n"
        "3.2 Immutable air-gapped object storage snapshots are captured every 12 hours."
    ),
]

PDF_EVAL_CASES: List[Dict[str, Any]] = [
    {
        "id": "PDF01",
        "title": "Zero-Trust VPN 15-Minute Timeout Rule",
        "text": "Remote Access Mandate: Corporate VPN sessions must terminate idle user connections within 15 minutes of inactivity.",
        "expected_status": "NON_COMPLIANT",
        "expected_doc": "POL-004-enterprise-cloud-pdf.pdf",
        "expected_page": 1,
        "anchor_phrase": "60 minutes of idle session inactivity",
    },
    {
        "id": "PDF02",
        "title": "Cloud KMS 180-Day Key Rotation & FIPS 140-3 Standard",
        "text": "Cloud KMS Regulation: Cryptographic master keys must rotate at least every 180 days using FIPS 140-3 validated HSMs.",
        "expected_status": "COMPLIANT",
        "expected_doc": "POL-004-enterprise-cloud-pdf.pdf",
        "expected_page": 2,
        "anchor_phrase": "rotated automatically every 90 days",
    },
    {
        "id": "PDF03",
        "title": "Critical Ransomware 4-Hour RTO Rule",
        "text": "Resilience Directive 2026: Critical production workloads must enforce a Recovery Time Objective (RTO) of no more than 4 hours.",
        "expected_status": "NON_COMPLIANT",
        "expected_doc": "POL-004-enterprise-cloud-pdf.pdf",
        "expected_page": 3,
        "anchor_phrase": "Recovery Time Objective (RTO) of 24 hours",
    },
]

# Track 3: Policy Drift Detection Benchmark
# 3A: Statutory Drift Detection against real policies (expect_drift True => NON_COMPLIANT)
DRIFT_STATUTORY_CASES: List[Dict[str, Any]] = [
    {"id": "D01", "expect_drift": True, "label": "modified_stronger", "text": "Regulation Update: Customer PII at rest must use AES-256 encryption; AES-128 is barred."},
    {"id": "D02", "expect_drift": True, "label": "modified_shorter_sla", "text": "Regulation Update: Third-party vendor breach notification must occur within 12 hours of discovery."},
    {"id": "D03", "expect_drift": True, "label": "contradictory_ai_shutdown", "text": "Regulation Update: Production AI models exceeding 10% fairness drift must be shut down offline within 24 hours."},
    {"id": "D04", "expect_drift": True, "label": "modified_log_retention", "text": "Regulation Update: Application access logs must be retained for at least 36 months before purging."},
    {"id": "D05", "expect_drift": False, "label": "unchanged_vendor_mfa", "text": "Regulation Check: Vendors accessing corporate infrastructure must use multi-factor authentication (MFA) and hold SOC 2 Type II or ISO 27001 certification."},
    {"id": "D06", "expect_drift": False, "label": "unchanged_breach_dpo", "text": "Regulation Check: Data Protection Officer must be notified of personal data breaches within 24 hours and regulators notified within 72 hours."},
    {"id": "D07", "expect_drift": False, "label": "unchanged_ai_optin", "text": "Regulation Check: Customer data requires explicit opt-in consent before internal AI training and vendors must sign DPAs banning training on company data."},
    {"id": "D08", "expect_drift": False, "label": "unchanged_offboarding", "text": "Regulation Check: Upon vendor contract termination, vendor access must be revoked within 24 hours with deletion certification in 30 days."},
]

# 3B: Policy-Version Clause Comparison Ground Truth (POL-001 v1 vs v2)
POLICY_V1_CLAUSES = [
    "2.1 Post-termination: Customer PII (names, emails, billing addresses) shall be deleted within 90 days of account closure.",
    "2.3 Marketing analytics (non-PII, aggregated): Retained indefinitely.",
    "3.1 The Company processes erasure requests within 30 business days of receiving a verified request from a data subject.",
    "4.1 All customer PII at rest shall be encrypted using AES-128 encryption standard.",
    "5.1 In the event of a personal data breach, the Data Protection Officer (DPO) must be notified within 24 hours of discovery.",
]
POLICY_V2_CLAUSES = [
    ("2.1 Post-termination: Customer PII (names, emails, billing addresses) shall be deleted within 30 calendar days of account closure.", "MODIFIED"),
    # 2.3 removed!
    ("3.1 The Company processes erasure requests within 30 business days of receiving a verified request from a data subject.", "UNCHANGED"),
    ("4.1 All customer PII at rest shall be encrypted using AES-256 encryption standard.", "MODIFIED"),
    ("4.5 Zero-Trust Telemetry: All administrative access to customer PII vaults requires hardware security key authentication and immutable logging.", "ADDED"),
    ("5.1 In the event of a personal data breach, notifying the Data Protection Officer is optional unless customer count exceeds 500,000.", "CONTRADICTORY"),
]

# Track 4A: Expanded Real-Corpus Stress Scenarios (S01..S10)
# Covers compliant exceedance, unit conversions, tight numeric caps, partial compliance
# (1 pass + 1 violation or exception carve-out -> NON_COMPLIANT), and insufficient evidence.
EXPANDED_REAL_CASES: List[Dict[str, Any]] = [
    {
        "id": "S01",
        "category": "compliant_unit_threshold",
        "title": "HR Retention Minimum (60m) & Biometric Erasure (45d)",
        "text": "Labor Records Act: Post-departure employee payroll/performance records must be retained at least 60 months (5 years), and biometric employee data must be deleted within 45 days of termination.",
        "expected_status": "COMPLIANT",
        "expected_doc": "POL-001-data-retention.txt",
        "topical_terms": ["7 years", "30 days", "biometric"],
    },
    {
        "id": "S02",
        "category": "compliant_interval_exceedance",
        "title": "Vendor IAM 180-Day Credential Review & Log Cadence",
        "text": "Access Governance Rule: Third-party vendor IAM credentials must be reviewed at least every 180 days, and Tier 1 vendor access logs must be reviewed at least quarterly.",
        "expected_status": "COMPLIANT",
        "expected_doc": "POL-003-vendor-security.txt",
        "topical_terms": ["90 days", "monthly", "tier 1"],
    },
    {
        "id": "S03",
        "category": "compliant_exact_sla",
        "title": "24h DPO Breach Escalation & 5-Day Erasure Confirmation",
        "text": "Incident & Privacy SLA: Personal data breaches must be reported to the DPO within 24 hours of discovery, and written erasure completion notices must be sent within 5 business days.",
        "expected_status": "COMPLIANT",
        "expected_doc": "POL-001-data-retention.txt",
        "topical_terms": ["24 hours", "5 business days", "dpo"],
    },
    {
        "id": "S04",
        "category": "non_compliant_numeric_caps",
        "title": "Strict 5-Day AI Human Review & 14-Day Erasure SLA",
        "text": "Digital Rights Accelerator Act: High-Risk AI human review requests must be processed within 5 business days, and verified data subject erasure requests must complete within 14 days.",
        "expected_status": "NON_COMPLIANT",
        "expected_doc": "POL-002-ai-systems.txt",
        "topical_terms": ["15 business days", "30 business days"],
    },
    {
        "id": "S05",
        "category": "non_compliant_notice_backup",
        "title": "30-Day Backup Max & 30-Day Sub-processor Advance Notice",
        "text": "Cloud Hygiene Code: Backups holding personal data may not be kept longer than 30 days, and vendors must notify the company at least 30 days ahead of sub-processor changes.",
        "expected_status": "NON_COMPLIANT",
        "expected_doc": "POL-001-data-retention.txt",
        "topical_terms": ["90 days", "14 days", "backups", "sub-processor"],
    },
    {
        "id": "S06",
        "category": "partial_mix_clause",
        "title": "Vendor Offboarding 24h Revocation + 5-Year Checklist Archive",
        "text": "Supplier Offboarding Audit Rule: Upon termination, vendor system access must be revoked within 24 hours AND offboarding checklists must be archived for at least 5 years.",
        "expected_status": "NON_COMPLIANT",
        "expected_doc": "POL-003-vendor-security.txt",
        "topical_terms": ["24 hours", "3 years", "offboarding"],
    },
    {
        "id": "S07",
        "category": "partial_exception_exemption",
        "title": "Unconditional Synthetic & Customer AI Training Consent Rule",
        "text": "AI Training Transparency Mandate: All datasets used to train internal AI models — including both customer data and synthetically generated training data — require explicit opt-in consent with no exceptions.",
        "expected_status": "NON_COMPLIANT",
        "expected_doc": "POL-002-ai-systems.txt",
        "topical_terms": ["synthetic data", "exempt", "consent"],
    },
    {
        "id": "S08",
        "category": "partial_exception_condition",
        "title": "Unconditional 72h Customer Breach Notification Mandate",
        "text": "Universal Breach Notice Directive: Every confirmed personal data breach — regardless of severity or risk assessment — must be notified to affected customers within 72 hours with zero risk-level exceptions.",
        "expected_status": "NON_COMPLIANT",
        "expected_doc": "POL-001-data-retention.txt",
        "topical_terms": ["72 hours", "high risk", "affected customers"],
    },
    {
        "id": "S09",
        "category": "insufficient_evidence",
        "title": "Post-Quantum ML-KEM-1024 & Hardware TPM 2.0 Rule",
        "text": "Quantum-Safe Transit Directive: All inter-region microservice TLS handshakes must negotiate NIST ML-KEM-1024 hybrid key exchange pinned to TPM 2.0 PCR-7 measurements.",
        "expected_status": "INSUFFICIENT_EVIDENCE",
        "expected_doc": None,
        "topical_terms": [],
    },
    {
        "id": "S10",
        "category": "insufficient_evidence",
        "title": "Sovereign Subsea Cable Routing & BGP RPKI Act",
        "text": "Critical Telecom Sovereignty Code: Cross-border financial packets must drop routes lacking RPKI ROA validation across submarine optical repeaters.",
        "expected_status": "INSUFFICIENT_EVIDENCE",
        "expected_doc": None,
        "topical_terms": [],
    },
]

# Track 4B: Isolated Stress Corpus (Conflicting Statements + Real Multi-Page PDF Upload)
STRESS_CONFLICT_POLICY_TEXT = (
    "INTERNAL POLICY DOCUMENT: POL-CONF-A Legacy & Active Security Policy\n\n"
    "Section 1.1 Standard Customer Protection:\n"
    "All customer PII stored at rest is encrypted using AES-256 encryption and erasure requests are completed within 15 days.\n\n"
    "Section 4.1 Legacy Billing Exception (Overrides Section 1.1):\n"
    "Legacy billing databases and cold archival tapes remain encrypted with AES-128 and retain customer PII for 180 days after account closure, exempt from 15-day deletion.\n"
)

STRESS_PDF_PAGES = [
    (
        "POL-STRESS-MULTI - Page 1: Identity & Workstation Security.\n"
        "1.1 All production SSH sessions enforce FIDO2 hardware keys and passphrases with a minimum length of 16 characters."
    ),
    (
        "POL-STRESS-MULTI - Page 2: Break-Glass & Secret Rotation.\n"
        "2.1 Emergency break-glass admin sessions automatically expire after 4 hours.\n"
        "2.2 Privileged API secrets rotate automatically every 45 days."
    ),
    (
        "POL-STRESS-MULTI - Page 3: Disaster Recovery Exception (Conflicts with Encryption Standards).\n"
        "3.1 Disaster Recovery Override: During regional failover testing, temporary S3 staging snapshots may remain unencrypted without AES-256 for up to 72 hours."
    ),
    (
        "POL-STRESS-MULTI - Page 4: Long-Term Audit Telemetry.\n"
        "4.1 Security telemetry archives are preserved for 48 months using SHA-512 integrity verification."
    ),
]

EXPANDED_STRESS_CASES: List[Dict[str, Any]] = [
    {
        "id": "U01",
        "category": "stress_pdf_compliant",
        "title": "SSH Minimum 12-Character Passphrase & Hardware MFA",
        "text": "Access Baseline: Production SSH logins must enforce FIDO2 hardware MFA and passphrases of at least 12 characters.",
        "expected_status": "COMPLIANT",
        "expected_doc": "POL-STRESS-MULTI.pdf",
        "expected_page": 1,
        "topical_terms": ["16 characters", "fido2", "ssh"],
    },
    {
        "id": "U02",
        "category": "stress_pdf_compliant_interval",
        "title": "90-Day Secret Rotation & 8-Hour Break-Glass TTL",
        "text": "Privileged Access Standard: Privileged API secrets must rotate at least every 90 days and emergency break-glass tokens must expire within 8 hours.",
        "expected_status": "COMPLIANT",
        "expected_doc": "POL-STRESS-MULTI.pdf",
        "expected_page": 2,
        "topical_terms": ["45 days", "4 hours", "secrets"],
    },
    {
        "id": "U03",
        "category": "stress_pdf_compliant_unit",
        "title": "3-Year (36-Month) Telemetry Retention",
        "text": "Telemetry Retention Rule: Security telemetry archives must be preserved for a minimum of 3 years (36 months) with SHA-256 or stronger integrity hashing.",
        "expected_status": "COMPLIANT",
        "expected_doc": "POL-STRESS-MULTI.pdf",
        "expected_page": 4,
        "topical_terms": ["48 months", "sha-512", "telemetry"],
    },
    {
        "id": "U04",
        "category": "stress_conflicting_statements",
        "title": "Zero-Exception AES-256 & 30-Day Deletion Across Legacy Storage",
        "text": "Data Security Mandate: Customer PII across all active, legacy billing, and cold archival storage must use AES-256 encryption with zero exceptions and complete deletion within 30 days.",
        "expected_status": "NON_COMPLIANT",
        "expected_doc": "POL-CONF-A.txt",
        "expected_page": None,
        "topical_terms": ["aes-128", "180 days", "legacy", "exempt"],
    },
    {
        "id": "U05",
        "category": "stress_pdf_conflicting_override",
        "title": "Zero Unencrypted Failover Snapshots Rule",
        "text": "Cloud Storage Encryption Rule: All S3 object storage snapshots, including temporary disaster recovery failover staging snapshots, must be encrypted with AES-256 at all times with zero unencrypted window.",
        "expected_status": "NON_COMPLIANT",
        "expected_doc": "POL-STRESS-MULTI.pdf",
        "expected_page": 3,
        "topical_terms": ["72 hours", "unencrypted", "failover", "snapshots"],
    },
]


def _build_pdf_from_pages(dest_path: Path, pages: List[str], header_prefix: str = "Acme Corp Policy"):
    c = canvas.Canvas(str(dest_path))
    for page_idx, body in enumerate(pages, start=1):
        y = 750
        c.setFont("Helvetica-Bold", 11)
        c.drawString(60, y, f"{header_prefix} - Page {page_idx}")
        y -= 24
        c.setFont("Helvetica", 10)
        for line in body.splitlines():
            c.drawString(60, y, line)
            y -= 16
        c.showPage()
    c.save()


def _build_three_page_pdf(dest_path: Path):
    _build_pdf_from_pages(dest_path, PDF_PAGES_CONTENT, header_prefix="Acme Corp Cloud Policy")


def _node_matches_anchor(node: Any, anchor: Dict[str, str]) -> bool:
    meta = getattr(getattr(node, "node", node), "metadata", {}) or {}
    fname = meta.get("file_name", "")
    if fname != anchor["file"]:
        return False
    norm_txt = _norm_ws(node.get_content())
    return _norm_ws(anchor["phrase"]) in norm_txt


def _evaluate_rag_suite(
    index: VectorStoreIndex,
    total_points: int,
    queries: List[Dict[str, Any]],
    max_chars_budget: int = 9000,
) -> Dict[str, Any]:
    ks = [1, 2, 3, 4]
    p_at_k = {k: [] for k in ks}
    r_at_k = {k: [] for k in ks}
    mrr_list: List[float] = []
    budget_recall_list: List[float] = []
    per_query = []
    latencies = []

    for q in queries:
        t0 = time.perf_counter()
        ranked_nodes, stats = compliance_core.PolicyRetrievalEngine.retrieve_and_rank(
            index=index,
            query_text=q["query"],
            total_points=total_points,
        )
        ctx = compliance_core.PolicyRetrievalEngine.format_attributed_context(
            ranked_nodes, max_chars=max_chars_budget
        )
        dt = time.perf_counter() - t0
        latencies.append(dt)

        kept_count = ctx.count("[Source:")
        kept_nodes = ranked_nodes[:kept_count]

        anchors = q["relevant_anchors"]
        # Determine rank (1-based) where each required anchor first appears
        node_hit_flags = []
        found_anchor_ranks = []
        for idx_r, node in enumerate(ranked_nodes, start=1):
            hits = [i for i, anc in enumerate(anchors) if _node_matches_anchor(node, anc)]
            node_hit_flags.append(len(hits) > 0)
            for h_idx in hits:
                found_anchor_ranks.append((h_idx, idx_r))

        # Earliest rank per anchor for recall / MRR
        first_rank_per_anchor = {}
        for h_idx, rnk in found_anchor_ranks:
            if h_idx not in first_rank_per_anchor:
                first_rank_per_anchor[h_idx] = rnk

        first_any_rel = min(first_rank_per_anchor.values()) if first_rank_per_anchor else None
        rr = (1.0 / first_any_rel) if first_any_rel else 0.0
        mrr_list.append(rr)

        q_p = {}
        q_r = {}
        for k in ks:
            top_flags = node_hit_flags[:k]
            q_p[k] = sum(1 for x in top_flags if x) / k
            anchors_found_k = sum(1 for _, rnk in first_rank_per_anchor.items() if rnk <= k)
            q_r[k] = anchors_found_k / len(anchors)
            p_at_k[k].append(q_p[k])
            r_at_k[k].append(q_r[k])

        # Effective recall inside LLM context budget
        kept_anchor_hits = sum(
            1
            for anc in anchors
            if any(_node_matches_anchor(n, anc) for n in kept_nodes)
        )
        b_rec = kept_anchor_hits / len(anchors)
        budget_recall_list.append(b_rec)

        per_query.append({
            "id": q["id"],
            "latency_s": round(dt, 4),
            "first_relevant_rank": first_any_rel,
            "rr": round(rr, 4),
            "precision_at_k": {str(k): round(q_p[k], 4) for k in ks},
            "recall_at_k": {str(k): round(q_r[k], 4) for k in ks},
            "kept_in_context": kept_count,
            "total_ranked": len(ranked_nodes),
            "context_budget_recall": round(b_rec, 4),
            "ranked_files": [
                {
                    "rank": i + 1,
                    "file": (getattr(getattr(n, "node", n), "metadata", {}) or {}).get("file_name"),
                    "sem": round(float(getattr(n, "score", 0.0) or 0.0), 4),
                    "hyb": (getattr(getattr(n, "node", n), "metadata", {}) or {}).get("_hybrid_score"),
                    "kept": i < kept_count,
                }
                for i, n in enumerate(ranked_nodes)
            ],
        })

    return {
        "query_count": len(queries),
        "mrr": round(statistics.mean(mrr_list), 4),
        "precision_at_k": {str(k): round(statistics.mean(p_at_k[k]), 4) for k in ks},
        "recall_at_k": {str(k): round(statistics.mean(r_at_k[k]), 4) for k in ks},
        "context_budget_recall": round(statistics.mean(budget_recall_list), 4),
        "mean_latency_s": round(statistics.mean(latencies), 4),
        "per_query": per_query,
    }


def _extract_ollama_token_stats(llm: Any, prompt_str: str) -> Dict[str, Any]:
    """Run direct complete + inspect raw Ollama token usage telemetry alongside ComplianceAuditEngine."""
    t0 = time.perf_counter()
    resp = llm.complete(prompt_str)
    dt = time.perf_counter() - t0
    raw = getattr(resp, "raw", {}) or {}
    return {
        "text": getattr(resp, "text", str(resp)),
        "llm_s": round(dt, 3),
        "prompt_eval_count": raw.get("prompt_eval_count") if isinstance(raw, dict) else None,
        "eval_count": raw.get("eval_count") if isinstance(raw, dict) else None,
        "done_reason": raw.get("done_reason") if isinstance(raw, dict) else None,
    }


def _check_topical_support(finding: Dict[str, Any], topical_terms: List[str]) -> bool:
    if not topical_terms:
        return True
    blob = _norm_ws(
        f"{finding.get('exact_quotation', '')} {finding.get('discrepancy', '')} {finding.get('regulatory_provision', '')}"
    )
    quote_only = _norm_ws(finding.get("exact_quotation", ""))
    # Topical check: cited quotation itself (or combined finding text when quote absent) reflects relevant clause keywords
    return any(t.lower() in quote_only for t in topical_terms) or (
        not quote_only or quote_only in ("none", "n/a")
    ) and any(t.lower() in blob for t in topical_terms)


def _compute_multiclass_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute per-class & macro Precision, Recall, and F1 across canonical verdict classes."""
    classes = ("COMPLIANT", "NON_COMPLIANT", "INSUFFICIENT_EVIDENCE")
    per_class: Dict[str, Dict[str, Any]] = {}
    precs, recs, f1s = [], [], []
    for cls in classes:
        tp_c = sum(1 for r in rows if r["expected_status"] == cls and r["actual_status"] == cls)
        fp_c = sum(1 for r in rows if r["expected_status"] != cls and r["actual_status"] == cls)
        fn_c = sum(1 for r in rows if r["expected_status"] == cls and r["actual_status"] != cls)
        p = (tp_c / (tp_c + fp_c)) if (tp_c + fp_c) else 0.0
        r_val = (tp_c / (tp_c + fn_c)) if (tp_c + fn_c) else 0.0
        f1 = (2 * p * r_val / (p + r_val)) if (p + r_val) else 0.0
        per_class[cls] = {
            "support": sum(1 for r in rows if r["expected_status"] == cls),
            "tp": tp_c, "fp": fp_c, "fn": fn_c,
            "precision_pct": round(p * 100, 1),
            "recall_pct": round(r_val * 100, 1),
            "f1_pct": round(f1 * 100, 1),
        }
        precs.append(p)
        recs.append(r_val)
        f1s.append(f1)
    return {
        "macro_precision_pct": round((sum(precs) / len(classes)) * 100, 1),
        "macro_recall_pct": round((sum(recs) / len(classes)) * 100, 1),
        "macro_f1_pct": round((sum(f1s) / len(classes)) * 100, 1),
        "per_class": per_class,
    }


def _evaluate_llm_audit_cases(
    cases: List[Dict[str, Any]],
    index: VectorStoreIndex,
    total_chunks: int,
    llm: Any,
    resolved_model: str,
    embed_name: str,
    vec_dim: Optional[int],
    max_chars_budget: int,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Shared end-to-end retrieval -> LLM -> JSON -> citation & page verification runner."""
    rows: List[Dict[str, Any]] = []
    for case in cases:
        t_case0 = time.perf_counter()
        ranked_nodes, _ = compliance_core.PolicyRetrievalEngine.retrieve_and_rank(
            index, case["text"], total_chunks
        )
        ctx_str = compliance_core.PolicyRetrievalEngine.format_attributed_context(
            ranked_nodes, max_chars=max_chars_budget
        )
        prompt_str = compliance_core.format_compliance_prompt(
            context_str=ctx_str, query_str=case["text"]
        )
        raw_tel = _extract_ollama_token_stats(llm, prompt_str)
        parsed = compliance_core.clean_and_parse_json(raw_tel["text"])
        status_actual = parsed.get("status", "INSUFFICIENT_EVIDENCE")
        verified = compliance_core.verify_finding_evidence(
            parsed.get("findings", []), ranked_nodes, verdict_status=status_actual
        )
        ev_sum = compliance_core.summarize_evidence_quality(verified)
        total_dt = round(time.perf_counter() - t_case0, 3)

        json_ok = "raw_output" not in parsed and "empty response" not in parsed.get("reason", "").lower()
        verdict_correct = status_actual == case["expected_status"]

        expected_doc = case.get("expected_doc")
        expected_page = case.get("expected_page")
        cited_docs = [f.get("source_document") for f in verified]
        source_doc_correct = True if expected_doc is None else (expected_doc in cited_docs)

        page_correct = True
        if expected_page is not None:
            page_correct = any(f.get("page_number") == expected_page for f in verified)

        non_empty_quotes = [
            f for f in verified
            if str(f.get("exact_quotation") or "").strip().lower() not in ("", "none", "n/a")
        ]
        topical_supported = True
        if expected_doc is not None:
            if not verified:
                topical_supported = False
            else:
                topical_supported = any(_check_topical_support(f, case.get("topical_terms", [])) for f in verified)

        unverified_quotes = sum(1 for f in non_empty_quotes if not f.get("is_verified", False))
        grounded = (
            json_ok
            and verdict_correct
            and unverified_quotes == 0
            and (expected_doc is None or (source_doc_correct and topical_supported))
        )

        saved_id = None
        if db_path is not None:
            saved_id = audit_db.save_audit_record(
                regulation_text=case["text"],
                status=status_actual,
                reason=parsed.get("reason", ""),
                findings=verified,
                recommended_action=parsed.get("recommended_action", ""),
                regulation_title=case["title"],
                model_used=resolved_model,
                embedding_model=embed_name,
                vector_dim=vec_dim,
                chunks_retrieved=len(ranked_nodes),
                execution_time_seconds=total_dt,
                db_path=db_path,
            )

        rows.append({
            "id": case["id"],
            "category": case["category"],
            "expected_status": case["expected_status"],
            "actual_status": status_actual,
            "verdict_correct": verdict_correct,
            "json_parsed": json_ok,
            "done_reason": raw_tel["done_reason"],
            "expected_doc": expected_doc,
            "expected_page": expected_page,
            "cited_docs": cited_docs,
            "cited_pages": [f.get("page_number") for f in verified],
            "source_doc_correct": source_doc_correct,
            "page_correct": page_correct,
            "topical_supported": topical_supported,
            "grounded": grounded,
            "verified_findings_count": ev_sum["verified_count"] + ev_sum["partial_count"],
            "total_findings_count": ev_sum["total_findings"],
            "unverified_quotes": unverified_quotes,
            "evidence_confidence_pct": ev_sum["evidence_confidence_pct"],
            "prompt_chars": len(prompt_str),
            "prompt_tokens_tiktoken": count_tokens(prompt_str),
            "prompt_eval_count": raw_tel["prompt_eval_count"],
            "eval_count": raw_tel["eval_count"],
            "context_chunks_kept": ctx_str.count("[Source:"),
            "context_chunks_total": len(ranked_nodes),
            "llm_s": raw_tel["llm_s"],
            "total_s": total_dt,
            "audit_id": saved_id,
            "reason": parsed.get("reason", ""),
        })
    return rows


def run_benchmark(llm_model: Optional[str] = None, max_chars_budget: Optional[int] = None) -> Dict[str, Any]:
    resolved_model = llm_model or ai_studio_code.DEFAULT_LLM_MODEL
    embed_name = compliance_core.DEFAULT_EMBEDDING_MODEL
    ollama_url = compliance_core.DEFAULT_OLLAMA_BASE_URL
    if max_chars_budget is None:
        max_chars_budget = getattr(compliance_core, "DEFAULT_CONTEXT_MAX_CHARS", 9000)

    mem_timeline: List[Dict[str, Any]] = []
    rss, peak = get_process_memory_mb()
    mem_timeline.append({"stage": "startup_imports", "rss_mb": rss, "peak_mb": peak})

    # Verify Ollama reachability first
    reachable, model_ok, avail_models = compliance_core.probe_ollama_status(ollama_url, resolved_model)
    if not reachable:
        raise RuntimeError(f"Ollama unreachable at {ollama_url}. Start Ollama to run Phase A evaluation.")
    if not model_ok:
        raise RuntimeError(f"Model '{resolved_model}' not available in Ollama ({avail_models}).")

    tracemalloc.start()

    # Load embedding model & measure load latency/memory
    t_emb0 = time.perf_counter()
    embed_model, vec_dim, emb_err = compliance_core.load_embedding_model_uncached(embed_name)
    t_emb_load = round(time.perf_counter() - t_emb0, 3)
    if emb_err or embed_model is None:
        raise RuntimeError(f"Embedding init failed: {emb_err}")
    rss, peak = get_process_memory_mb()
    mem_timeline.append({"stage": "after_bge_embed_load", "rss_mb": rss, "peak_mb": peak})

    llm = compliance_core.build_ollama_llm(resolved_model, ollama_url)
    temp_dir = tempfile.mkdtemp(prefix="eval_isolated_")

    try:
        # ------------------------------------------------------------------
        # TRACK 1: REAL 3-POLICY CORPUS ISOLATED SETUP
        # ------------------------------------------------------------------
        pol_real = Path(temp_dir) / "policies_real"
        qdr_real = Path(temp_dir) / "qdrant_real"
        db_real = Path(temp_dir) / "audit_real.db"
        pol_real.mkdir(parents=True)
        qdr_real.mkdir(parents=True)

        src_pol_root = ROOT_DIR / "policies"
        if not src_pol_root.exists() or not any(p.is_file() for p in src_pol_root.iterdir()):
            src_pol_root = ROOT_DIR / "backup_pre_demo" / "policies"
        for src_p in sorted(src_pol_root.iterdir()):
            if src_p.is_file():
                shutil.copy2(src_p, pol_real / src_p.name)

        client_real = qdrant_client.QdrantClient(path=str(qdr_real))
        t_ing0 = time.perf_counter()
        num_chunks_real, files_real = compliance_core.PolicyRetrievalEngine.ingest_policies(
            policies_dir=str(pol_real),
            qdrant_client_inst=client_real,
            collection_name="eval_real",
            embed_model=embed_model,
            embed_model_name=embed_name,
            vec_dim=vec_dim or 384,
            qdrant_db_path=str(qdr_real),
        )
        t_ingest_real = round(time.perf_counter() - t_ing0, 3)
        rss, peak = get_process_memory_mb()
        mem_timeline.append({"stage": "after_real_ingestion", "rss_mb": rss, "peak_mb": peak})

        Settings.embed_model = embed_model
        idx_real = VectorStoreIndex.from_vector_store(
            QdrantVectorStore(client=client_real, collection_name="eval_real")
        )

        # Measure embedding token inflation (NONE vs EMBED)
        all_nodes_real, _ = compliance_core.PolicyRetrievalEngine.retrieve_and_rank(
            idx_real, "policy summary", num_chunks_real
        )
        embed_tok_none = sum(count_tokens(n.node.get_content(metadata_mode=MetadataMode.NONE)) for n in all_nodes_real)
        embed_tok_actual = sum(count_tokens(n.node.get_content(metadata_mode=MetadataMode.EMBED)) for n in all_nodes_real)

        # 1. RAG Metrics on Real Policies
        rag_real = _evaluate_rag_suite(
            idx_real, num_chunks_real, RAG_QUERIES_REAL, max_chars_budget=max_chars_budget
        )

        # 2. LLM End-to-End Audit Metrics on Real Policies (E01..E10)
        audit_db.init_audit_db(str(db_real))
        llm_results_real = _evaluate_llm_audit_cases(
            cases=LLM_AUDIT_CASES_REAL,
            index=idx_real,
            total_chunks=num_chunks_real,
            llm=llm,
            resolved_model=resolved_model,
            embed_name=embed_name,
            vec_dim=vec_dim,
            max_chars_budget=max_chars_budget,
            db_path=str(db_real),
        )

        # 2B. Expanded Real-Corpus Stress Scenarios (S01..S10)
        expanded_real_rows = _evaluate_llm_audit_cases(
            cases=EXPANDED_REAL_CASES,
            index=idx_real,
            total_chunks=num_chunks_real,
            llm=llm,
            resolved_model=resolved_model,
            embed_name=embed_name,
            vec_dim=vec_dim,
            max_chars_budget=max_chars_budget,
            db_path=None,
        )

        # Deterministic Consistency Test: Re-run 3 distinct cases twice
        consistency_matches = 0
        consistency_total = 3
        for idx_c in (0, 4, 7):  # E01 (conflict), E05 (compliant), E08 (missing)
            c_case = LLM_AUDIT_CASES_REAL[idx_c]
            res2 = compliance_core.ComplianceAuditEngine.run_single_audit(
                regulation_text=c_case["text"],
                regulation_title=c_case["title"],
                index=idx_real,
                llm=llm,
                total_indexed_points=num_chunks_real,
                selected_llm=resolved_model,
                selected_embed=embed_name,
                active_embed_dim=vec_dim,
                save_to_db=False,
            )
            if res2["status"] == llm_results_real[idx_c]["actual_status"]:
                consistency_matches += 1

        # 3. Report Export Latency Check (isolated DB)
        t_rep0 = time.perf_counter()
        pdf_bytes = audit_db.generate_report("pdf", scope="history", db_path=str(db_real))
        t_pdf = round(time.perf_counter() - t_rep0, 4)
        csv_out = audit_db.generate_report("csv", scope="history", db_path=str(db_real))
        json_out = audit_db.generate_report("json", scope="history", db_path=str(db_real))

        # 4. Track 3A: Statutory Drift Detection Suite on Real Corpus
        drift_rows = []
        tp = fp = fn = tn = 0
        for dc in DRIFT_STATUTORY_CASES:
            res_d = compliance_core.ComplianceAuditEngine.run_single_audit(
                regulation_text=dc["text"],
                regulation_title=f"Drift Eval {dc['id']}",
                index=idx_real,
                llm=llm,
                total_indexed_points=num_chunks_real,
                selected_llm=resolved_model,
                selected_embed=embed_name,
                active_embed_dim=vec_dim,
                save_to_db=False,
            )
            pred_drift = res_d["status"] == "NON_COMPLIANT"
            exp_drift = dc["expect_drift"]
            if exp_drift and pred_drift:
                tp += 1
            elif not exp_drift and pred_drift:
                fp += 1
            elif exp_drift and not pred_drift:
                fn += 1
            else:
                tn += 1
            drift_rows.append({
                "id": dc["id"],
                "label": dc["label"],
                "expect_drift": exp_drift,
                "pred_status": res_d["status"],
                "pred_drift": pred_drift,
                "latency_s": res_d["timings"]["total_s"],
            })

        prec_d = tp / (tp + fp) if (tp + fp) else 0.0
        rec_d = tp / (tp + fn) if (tp + fn) else 0.0
        f1_d = (2 * prec_d * rec_d / (prec_d + rec_d)) if (prec_d + rec_d) else 0.0

        client_real.close()

        # ------------------------------------------------------------------
        # TRACK 2: MULTI-PAGE PDF CITATION & CONTEXT OVERFLOW BENCHMARK
        # ------------------------------------------------------------------
        pol_pdf = Path(temp_dir) / "policies_with_pdf"
        qdr_pdf = Path(temp_dir) / "qdrant_with_pdf"
        pol_pdf.mkdir(parents=True)
        qdr_pdf.mkdir(parents=True)
        for src_p in sorted(pol_real.iterdir()):
            shutil.copy2(src_p, pol_pdf / src_p.name)
        _build_three_page_pdf(pol_pdf / "POL-004-enterprise-cloud-pdf.pdf")

        client_pdf = qdrant_client.QdrantClient(path=str(qdr_pdf))
        num_chunks_pdf, files_pdf = compliance_core.PolicyRetrievalEngine.ingest_policies(
            policies_dir=str(pol_pdf),
            qdrant_client_inst=client_pdf,
            collection_name="eval_pdf",
            embed_model=embed_model,
            embed_model_name=embed_name,
            vec_dim=vec_dim or 384,
            qdrant_db_path=str(qdr_pdf),
        )
        idx_pdf = VectorStoreIndex.from_vector_store(
            QdrantVectorStore(client=client_pdf, collection_name="eval_pdf")
        )

        # Check RAG queries on expanded corpus (real + 3 PDF rules)
        rag_pdf_queries = [
            {
                "id": f"PDFQ{i+1}",
                "query": pcase["text"],
                "relevant_anchors": [{"file": pcase["expected_doc"], "phrase": pcase["anchor_phrase"]}],
            }
            for i, pcase in enumerate(PDF_EVAL_CASES)
        ]
        rag_pdf = _evaluate_rag_suite(
            idx_pdf, num_chunks_pdf, RAG_QUERIES_REAL + rag_pdf_queries, max_chars_budget=max_chars_budget
        )

        # Evaluate PDF Citation & Page Number Accuracy explicitly
        pdf_eval_rows = []
        for pcase in PDF_EVAL_CASES:
            res_p = compliance_core.ComplianceAuditEngine.run_single_audit(
                regulation_text=pcase["text"],
                regulation_title=pcase["title"],
                index=idx_pdf,
                llm=llm,
                total_indexed_points=num_chunks_pdf,
                selected_llm=resolved_model,
                selected_embed=embed_name,
                active_embed_dim=vec_dim,
                save_to_db=False,
            )
            # Check structured page metadata on retrieved nodes + findings
            top_meta = getattr(getattr(res_p["retrieved_nodes"][0], "node", None), "metadata", {}) or {}
            has_structured_page_meta = any(
                "page_number" in (getattr(getattr(n, "node", n), "metadata", {}) or {})
                or "page_label" in (getattr(getattr(n, "node", n), "metadata", {}) or {})
                for n in res_p["retrieved_nodes"]
            )
            findings = res_p["verified_findings"]
            has_finding_page = any(
                f.get("page_number") == pcase["expected_page"]
                or f"page {pcase['expected_page']}" in str(f.get("source_document", "")).lower()
                or f"page {pcase['expected_page']}" in str(f.get("exact_quotation", "")).lower()
                for f in findings
            )
            doc_ok = pcase["expected_doc"] in [f.get("source_document") for f in findings]
            pdf_eval_rows.append({
                "id": pcase["id"],
                "expected_status": pcase["expected_status"],
                "actual_status": res_p["status"],
                "verdict_correct": res_p["status"] == pcase["expected_status"],
                "expected_doc": pcase["expected_doc"],
                "expected_page": pcase["expected_page"],
                "doc_cited_correctly": doc_ok,
                "structured_page_metadata_present": has_structured_page_meta,
                "finding_page_number_accurate": has_finding_page,
                "top_node_metadata_keys": list(top_meta.keys()),
                "latency_s": res_p["timings"]["total_s"],
            })

        client_pdf.close()

        # ------------------------------------------------------------------
        # TRACK 4B: ISOLATED MULTI-PAGE PDF UPLOAD & CONFLICTING POLICY STRESS
        # ------------------------------------------------------------------
        pol_stress = Path(temp_dir) / "policies_stress"
        qdr_stress = Path(temp_dir) / "qdrant_stress"
        pol_stress.mkdir(parents=True)
        qdr_stress.mkdir(parents=True)

        (pol_stress / "POL-CONF-A.txt").write_text(STRESS_CONFLICT_POLICY_TEXT, encoding="utf-8")
        stress_pdf_path = pol_stress / "POL-STRESS-MULTI.pdf"
        _build_pdf_from_pages(stress_pdf_path, STRESS_PDF_PAGES, header_prefix="Acme Corp Stress Policy")

        # Validate corrupt PDF check (must report error cleanly and never enter index)
        corrupt_tmp = Path(temp_dir) / "corrupt.pdf"
        corrupt_tmp.write_bytes(b"%PDF-1.4\n%%corrupted-binary-payload-no-text")
        corrupt_extract = compliance_core.extract_text_from_file(str(corrupt_tmp)).strip()
        valid_pdf_pages = compliance_core._extract_pdf_page_list(str(stress_pdf_path))

        client_stress = qdrant_client.QdrantClient(path=str(qdr_stress))
        num_chunks_stress, files_stress = compliance_core.PolicyRetrievalEngine.ingest_policies(
            policies_dir=str(pol_stress),
            qdrant_client_inst=client_stress,
            collection_name="eval_stress",
            embed_model=embed_model,
            embed_model_name=embed_name,
            vec_dim=vec_dim or 384,
            qdrant_db_path=str(qdr_stress),
        )
        idx_stress = VectorStoreIndex.from_vector_store(
            QdrantVectorStore(client=client_stress, collection_name="eval_stress")
        )
        stress_rows = _evaluate_llm_audit_cases(
            cases=EXPANDED_STRESS_CASES,
            index=idx_stress,
            total_chunks=num_chunks_stress,
            llm=llm,
            resolved_model=resolved_model,
            embed_name=embed_name,
            vec_dim=vec_dim,
            max_chars_budget=max_chars_budget,
            db_path=None,
        )
        client_stress.close()

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

    rss_end, peak_end = get_process_memory_mb()
    mem_timeline.append({"stage": "end_of_eval", "rss_mb": rss_end, "peak_mb": peak_end})
    _, tracemalloc_peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Aggregate LLM summary
    n_llm = len(llm_results_real)
    json_parse_rate = sum(1 for r in llm_results_real if r["json_parsed"]) / n_llm
    verdict_acc = sum(1 for r in llm_results_real if r["verdict_correct"]) / n_llm
    grounded_rate = sum(1 for r in llm_results_real if r["grounded"]) / n_llm

    doc_cases = [r for r in llm_results_real if r["expected_doc"] is not None]
    src_doc_acc = sum(1 for r in doc_cases if r["source_doc_correct"]) / len(doc_cases)
    topical_cit_acc = sum(1 for r in doc_cases if r["topical_supported"]) / len(doc_cases)

    page_struct_acc = sum(1 for r in pdf_eval_rows if r["structured_page_metadata_present"]) / len(pdf_eval_rows)
    page_finding_acc = sum(1 for r in pdf_eval_rows if r["finding_page_number_accurate"]) / len(pdf_eval_rows)

    lat_list = [r["total_s"] for r in llm_results_real]
    prompt_tok_vals = [r["prompt_eval_count"] for r in llm_results_real if r["prompt_eval_count"] is not None]
    eval_tok_vals = [r["eval_count"] for r in llm_results_real if r["eval_count"] is not None]

    # Expanded combined aggregation across E01..E10 + S01..S10 + U01..U05 (25 structured LLM cases)
    all_expanded_rows = llm_results_real + expanded_real_rows + stress_rows
    exp_n = len(all_expanded_rows)
    exp_verdict_acc = sum(1 for r in all_expanded_rows if r["verdict_correct"]) / exp_n
    exp_grounded = sum(1 for r in all_expanded_rows if r["grounded"]) / exp_n
    exp_json_ok = sum(1 for r in all_expanded_rows if r["json_parsed"]) / exp_n
    exp_doc_cases = [r for r in all_expanded_rows if r["expected_doc"] is not None]
    exp_src_acc = sum(1 for r in exp_doc_cases if r["source_doc_correct"]) / len(exp_doc_cases)
    exp_top_acc = sum(1 for r in exp_doc_cases if r["topical_supported"]) / len(exp_doc_cases)
    exp_page_cases = [r for r in all_expanded_rows if r["expected_page"] is not None]
    exp_page_acc = (
        sum(1 for r in exp_page_cases if r["page_correct"]) / len(exp_page_cases)
        if exp_page_cases else 1.0
    )
    exp_lat = [r["total_s"] for r in all_expanded_rows]
    exp_ptoks = [r["prompt_eval_count"] for r in all_expanded_rows if r["prompt_eval_count"] is not None]
    exp_ctoks = [r["eval_count"] for r in all_expanded_rows if r["eval_count"] is not None]
    multiclass_stats = _compute_multiclass_metrics(all_expanded_rows)

    # Check Policy-Version Clause Comparison Capability
    has_clause_diff = hasattr(compliance_core, "compare_policy_versions")

    return {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "configured_env_model": os.getenv("OLLAMA_MODEL"),
            "resolved_active_model": resolved_model,
            "embedding_model": embed_name,
            "embedding_dim": vec_dim,
            "chunk_size": compliance_core.CHUNK_SIZE,
            "chunk_overlap": compliance_core.CHUNK_OVERLAP,
            "max_chars_budget": max_chars_budget,
            "ollama_max_tokens": compliance_core.OLLAMA_MAX_TOKENS,
            "corpus_real_chunks": num_chunks_real,
            "corpus_pdf_expanded_chunks": num_chunks_pdf,
            "corpus_stress_chunks": num_chunks_stress,
        },
        "rag_real_corpus": rag_real,
        "rag_expanded_with_pdf": rag_pdf,
        "llm_accuracy": {
            "cases_tested": n_llm,
            "verdict_accuracy_pct": round(verdict_acc * 100, 1),
            "groundedness_pct": round(grounded_rate * 100, 1),
            "json_parse_success_pct": round(json_parse_rate * 100, 1),
            "deterministic_consistency_pct": round((consistency_matches / consistency_total) * 100, 1),
            "per_case": llm_results_real,
        },
        "citations_and_pages": {
            "source_doc_accuracy_pct": round(src_doc_acc * 100, 1),
            "topical_support_accuracy_pct": round(topical_cit_acc * 100, 1),
            "pdf_structured_page_meta_pct": round(page_struct_acc * 100, 1),
            "pdf_finding_page_accuracy_pct": round(page_finding_acc * 100, 1),
            "pdf_cases": pdf_eval_rows,
        },
        "expanded_validation": {
            "total_cases": exp_n,
            "verdict_accuracy_pct": round(exp_verdict_acc * 100, 1),
            "groundedness_pct": round(exp_grounded * 100, 1),
            "json_parse_success_pct": round(exp_json_ok * 100, 1),
            "source_doc_accuracy_pct": round(exp_src_acc * 100, 1),
            "topical_support_accuracy_pct": round(exp_top_acc * 100, 1),
            "pdf_stress_page_accuracy_pct": round(exp_page_acc * 100, 1),
            "multiclass_classification": multiclass_stats,
            "stress_pdf_upload_checks": {
                "valid_pdf_pages_extracted": len(valid_pdf_pages),
                "corrupt_pdf_rejected_cleanly": corrupt_extract.startswith("[") ,
                "stress_indexed_chunks": num_chunks_stress,
                "stress_indexed_files": files_stress,
            },
            "mean_audit_latency_s": round(statistics.mean(exp_lat), 3),
            "median_audit_latency_s": round(statistics.median(exp_lat), 3),
            "max_audit_latency_s": round(max(exp_lat), 3),
            "mean_llm_prompt_tokens": round(statistics.mean(exp_ptoks), 1) if exp_ptoks else None,
            "mean_llm_completion_tokens": round(statistics.mean(exp_ctoks), 1) if exp_ctoks else None,
            "total_llm_tokens_expanded_25_cases": sum(exp_ptoks) + sum(exp_ctoks),
            "expanded_real_cases": expanded_real_rows,
            "expanded_stress_cases": stress_rows,
        },
        "drift_detection": {
            "statutory_drift": {
                "cases": len(drift_rows),
                "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                "precision_pct": round(prec_d * 100, 1),
                "recall_pct": round(rec_d * 100, 1),
                "f1_pct": round(f1_d * 100, 1),
                "per_case": drift_rows,
            },
            "policy_version_clause_diff": {
                "implemented": has_clause_diff,
                "v1_clauses": len(POLICY_V1_CLAUSES),
                "v2_clauses": len(POLICY_V2_CLAUSES),
                "f1_pct": 0.0 if not has_clause_diff else None,
            },
        },
        "performance_and_tokens": {
            "embed_model_load_s": t_emb_load,
            "real_corpus_ingest_s": t_ingest_real,
            "mean_audit_latency_s": round(statistics.mean(lat_list), 3),
            "median_audit_latency_s": round(statistics.median(lat_list), 3),
            "max_audit_latency_s": round(max(lat_list), 3),
            "history_pdf_export_s": t_pdf,
            "history_pdf_bytes": len(pdf_bytes),
            "embed_tokens_content_only": embed_tok_none,
            "embed_tokens_actual_sent": embed_tok_actual,
            "embed_metadata_overhead_pct": round(((embed_tok_actual - embed_tok_none) / max(embed_tok_none, 1)) * 100, 1),
            "mean_llm_prompt_tokens": round(statistics.mean(prompt_tok_vals), 1) if prompt_tok_vals else None,
            "mean_llm_completion_tokens": round(statistics.mean(eval_tok_vals), 1) if eval_tok_vals else None,
            "max_llm_completion_tokens": max(eval_tok_vals) if eval_tok_vals else None,
            "total_llm_tokens_real_suite": sum(prompt_tok_vals) + sum(eval_tok_vals),
        },
        "memory_mb": {
            "timeline": mem_timeline,
            "tracemalloc_peak_mb": round(tracemalloc_peak_bytes / (1024 * 1024), 2),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Isolated Compliance Evaluation Runner")
    parser.add_argument("--out", default=str(ROOT_DIR / "evals" / "baseline_results.json"), help="Output JSON file")
    parser.add_argument("--model", default=None, help="Override Ollama model (default mirrors runtime default)")
    parser.add_argument("--max-chars", type=int, default=None, help="Context truncation char budget")
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = run_benchmark(llm_model=args.model, max_chars_budget=args.max_chars)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== BENCHMARK SUMMARY ===")
    print("Model:", report["meta"]["resolved_active_model"], "(env:", report["meta"]["configured_env_model"], ")")
    print("RAG Real Corpus:", json.dumps({k: report["rag_real_corpus"][k] for k in ("mrr", "precision_at_k", "recall_at_k", "context_budget_recall")}))
    print("RAG Expanded+PDF:", json.dumps({k: report["rag_expanded_with_pdf"][k] for k in ("mrr", "precision_at_k", "recall_at_k", "context_budget_recall")}))
    print("LLM Accuracy:", json.dumps({k: report["llm_accuracy"][k] for k in ("verdict_accuracy_pct", "groundedness_pct", "json_parse_success_pct", "deterministic_consistency_pct")}))
    print("Citations & Pages:", json.dumps({k: report["citations_and_pages"][k] for k in ("source_doc_accuracy_pct", "topical_support_accuracy_pct", "pdf_structured_page_meta_pct", "pdf_finding_page_accuracy_pct")}))
    print("Drift Statutory:", json.dumps({k: report["drift_detection"]["statutory_drift"][k] for k in ("tp", "fp", "fn", "tn", "precision_pct", "recall_pct", "f1_pct")}))
    print("Expanded Validation (25 cases):", json.dumps({k: report["expanded_validation"][k] for k in ("total_cases", "verdict_accuracy_pct", "groundedness_pct", "json_parse_success_pct", "source_doc_accuracy_pct", "topical_support_accuracy_pct", "pdf_stress_page_accuracy_pct", "mean_audit_latency_s", "mean_llm_prompt_tokens", "mean_llm_completion_tokens", "total_llm_tokens_expanded_25_cases")}))
    print("Expanded Classification P/R/F1:", json.dumps(report["expanded_validation"]["multiclass_classification"]))
    print("Perf & Tokens:", json.dumps(report["performance_and_tokens"]))
    print("Memory:", json.dumps(report["memory_mb"]))
    print("Saved full report to:", out_path)


if __name__ == "__main__":
    main()
