"""Core Compliance Intelligence Engine Modules.

Consolidates:
1. Unified Regulatory Benchmarks Registry (shared by Audit Engine & Drift Analysis)
2. Document & Input Pipeline (PDF/TXT/MD extraction & input normalization)
3. Intelligent Policy Retrieval Engine (Full-corpus semantic + lexical hybrid ranking)
4. Evidence-Based Compliance Analysis (JSON parsing + citation & source verification)
5. Unified Compliance Audit Engine (Single, Batch, Multi-PDF, and Drift orchestration)

100% offline local architecture (Ollama + HuggingFace Embeddings + Local Qdrant).
"""

import os
import re
import json
import math
import time
import shutil
import logging
import urllib.parse
import urllib.request
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

import pypdf
import qdrant_client
from dotenv import load_dotenv
from llama_index.core import (
    Document,
    PromptTemplate,
    Settings,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.vector_stores.qdrant import QdrantVectorStore

import audit_db

# Load local .env before resolving configuration defaults (process env vars take precedence)
load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))

# --- Canonical Configuration Defaults ---
DEFAULT_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_LLM_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
DEFAULT_EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

DEFAULT_POLICIES_DIR = "./policies"
DEFAULT_QDRANT_DB_PATH = os.getenv("QDRANT_PATH", "./qdrant_db")
DEFAULT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "policies")

OLLAMA_KEEP_ALIVE = "30m"
OLLAMA_MAX_TOKENS = 1024
DEFAULT_CONTEXT_WINDOW = 6144
DEFAULT_CONTEXT_MAX_CHARS = 13500
CHUNK_SIZE = 512
CHUNK_OVERLAP = 64

STOPWORDS = frozenset({
    "the", "and", "for", "that", "with", "this", "from", "are", "was", "were",
    "will", "shall", "must", "may", "can", "all", "any", "not", "but", "into",
    "upon", "within", "under", "about", "such", "their", "they", "them", "have",
    "has", "had", "been", "being", "also", "other", "than", "then", "more", "most",
    "only", "each", "both", "which", "when", "where", "while", "who", "whom",
    "be", "in", "is", "of", "or", "to", "by", "as", "an", "at", "on", "it",
    "if", "do", "so", "up", "nor", "via", "per", "its", "our", "you", "your",
    "require", "requires", "required", "requirement", "requirements",
    "policy", "policies", "regulation", "section", "article", "control", "company",
})


# --- Unified Canonical Prompt Template ---
COMPLIANCE_PROMPT_TEMPLATE_STR = (
    "Compare the REGULATION below against the INTERNAL POLICY CONTEXT and return a JSON compliance verdict.\n"
    "Rules:\n"
    "1. Evidence & Citations: Use ONLY evidence present in INTERNAL POLICY CONTEXT and cite exact [Source: filename] "
    "(and Page number when present) from each chunk header. Do not invent policy text.\n"
    "2. Numerical, Temporal & Unit Comparisons:\n"
    "   - Normalize equivalent units before comparing (1 year = 12 months = 365 days; 1 day = 24 hours; 1 hour = 60 minutes).\n"
    "   - Recurring intervals, timeouts, deadlines, and RTO/SLA limits ('within X', 'no more than X', 'at least every X'): "
    "a SHORTER interval or smaller delay means faster or more frequent enforcement and IS COMPLIANT; "
    "a LONGER interval or delay violates the limit and IS NON_COMPLIANT.\n"
    "   - Upper limits, maximum caps & strict ceilings ('at most X', 'no more than X', 'maximum X', 'X or less', 'X or fewer', 'less than X', 'fewer than X', 'under X', 'up to X', 'not exceed X'): "
    "a policy value EXCEEDING the cap (or equal to X for strict 'less than'/'under') violates the rule and MUST be marked NON_COMPLIANT — "
    "NEVER treat a larger number or longer length (e.g., policy 'at least 12 characters' vs '10 digits or less' or 'less than 10') as compliant.\n"
    "   - Exact value, 'only' constraints, and fixed target values ('N <unit> only', 'only N <unit>', 'exactly N <unit>', 'strictly N <unit>', 'the password is of N length', 'must be N characters'): "
    "unless the rule explicitly says 'at least' or 'minimum', policy values differing from N (higher or lower, such as policy 'at least 12 characters' vs '10 characters only' or '11 length') conflict with the stated target and MUST be marked NON_COMPLIANT.\n"
    "   - Minimum retention durations, minimum counts/lengths, and security strength floors ('retained at least X', 'minimum X', 'at least N characters', 'or stronger'): "
    "a LONGER retention, LARGER minimum count/length, or STRONGER cipher (e.g., AES-256 over AES-128) IS COMPLIANT; "
    "a SHORTER retention, SMALLER value, or weaker cipher IS NON_COMPLIANT.\n"
    "   - Verify unit/type alignment carefully, while treating equivalent password/token length nouns ('characters', 'chars', 'letters', 'digits', 'length') as the SAME length unit when checking length counts (e.g., policy 'at least 12 characters' SATISFIES 'at least 12 length', 'atleast 12 length', or 'at least 12 letters' — NEVER invent a unit mismatch). Only flag character-type restrictions when the rule explicitly limits composition (e.g., 'digits only', 'numeric only', 'letters only') or states a differing number. Never assume an aligned stricter control is compliant when the regulation sets an upper limit, exact 'only' count, or a differing target value.\n"
    "3. Verdict Selection, Per-Clause Evaluation & Cross-Field Consistency:\n"
    "   - INSUFFICIENT_EVIDENCE: If INTERNAL POLICY CONTEXT contains NO policy clause governing the specific subject or regulated workflow (do NOT treat unrelated internal clauses as gaps or compliance violations for an unaddressed external domain), set \"findings\": [] and return INSUFFICIENT_EVIDENCE.\n"
    "   - COMPLIANT: Relevant clauses govern the regulation and satisfy every provision with NO contradicting clauses or disqualifying exceptions.\n"
    "   - NON_COMPLIANT: Relevant clauses govern the topic AND if ANY mandatory provision or clause contradicts, falls short of, violates a threshold/limit, omits part of an addressed rule, or creates an unpermitted exception, overall \"status\" MUST be NON_COMPLIANT.\n"
    "   - Independent Per-Clause Evaluation & Consistency: Evaluate EACH regulatory clause independently via findings[].clause_status ('COMPLIANT' | 'NON_COMPLIANT' | 'INSUFFICIENT_EVIDENCE'). In a multi-clause check where one clause fails and another matches, keep the matching clause's clause_status as 'COMPLIANT' and its recommended_action as 'None', while marking the failing clause 'NON_COMPLIANT' with its remediation. Whenever overall status is NON_COMPLIANT, NEVER write 'No action required' or 'compliant' in overall reason or overall recommended_action — always summarize the gap and state concrete policy changes needed.\n"
    "4. Output raw JSON ONLY matching this exact key order (if applicable clauses exist, evaluate findings and reason BEFORE choosing status; if unaddressed, set \"findings\": [] and choose INSUFFICIENT_EVIDENCE) — "
    "no markdown fences, no prose, no thinking tags.\n\n"
    "INTERNAL POLICY CONTEXT:\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n\n"
    "REGULATION:\n"
    "{query_str}\n\n"
    "JSON schema (required keys in order):\n"
    "{\n"
    '  "findings": [{\n'
    '    "source_document": "<exact filename from [Source: ...] header>",\n'
    '    "page_number": null,\n'
    '    "exact_quotation": "<verbatim quotation from context or None>",\n'
    '    "regulatory_provision": "<specific provision evaluated>",\n'
    '    "discrepancy": "<concrete policy value vs required value and pass or fail outcome>",\n'
    '    "clause_status": "NON_COMPLIANT" | "COMPLIANT" | "INSUFFICIENT_EVIDENCE",\n'
    '    "recommended_action": "<actionable remediation for this clause, or None if COMPLIANT>",\n'
    '    "confidence_assessment": "<High | Medium | Low with brief justification>"\n'
    '  }],\n'
    '  "reason": "<concise executive summary stating exact policy vs regulation comparison (max 2 sentences)>",\n'
    '  "recommended_action": "<overall remediation or None>",\n'
    '  "status": "NON_COMPLIANT" | "COMPLIANT" | "INSUFFICIENT_EVIDENCE",\n'
    '  "limitations": "Automated screening; requires legal counsel review."\n'
    "}\n"
)
COMPLIANCE_PROMPT_TEMPLATE = PromptTemplate(COMPLIANCE_PROMPT_TEMPLATE_STR)

_DURATION_PATTERN = re.compile(
    r"\b(every\s+)?(\d+(?:\.\d+)?)\s*(minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|yrs?)\b",
    re.IGNORECASE,
)
_AT_LEAST_EVERY_PATTERN = re.compile(
    r"\bat\s+least\s+every\s+(\d+(?:\.\d+)?)\s*(minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|yrs?)\b",
    re.IGNORECASE,
)


def _norm_time_unit(raw_unit: str) -> str:
    u = raw_unit.lower().rstrip("s")
    if u in ("min", "minute"):
        return "minute"
    if u in ("hr", "hour"):
        return "hour"
    if u == "yr":
        return "year"
    return u


def build_temporal_normalization_note(query_str: str, context_str: str) -> str:
    """Emit concise unit-bridge & cadence notes only for matching-topic clauses with differing time units."""
    q_txt = query_str or ""
    c_txt = context_str or ""
    reg_matches = list(_DURATION_PATTERN.finditer(q_txt))
    if not reg_matches or not _DURATION_PATTERN.search(c_txt):
        return ""

    def _stem_terms(txt: str) -> set:
        raw = re.findall(r"[a-z0-9]{3,}", txt.lower())
        out = set()
        for w in raw:
            if w in STOPWORDS or w.isdigit():
                continue
            out.add(w[:-1] if len(w) > 4 and w.endswith("s") else w)
        return out

    q_terms = _stem_terms(q_txt)
    reg_units = {_norm_time_unit(m.group(3)) for m in reg_matches}

    # Find durations inside policy sentences topically overlapping the regulation query (never leak unrelated chunks)
    relevant_ctx_matches = []
    for sent in re.split(r"(?<=[.!?])\s+|\n+", c_txt):
        if not sent or not _DURATION_PATTERN.search(sent):
            continue
        if len(q_terms & _stem_terms(sent)) >= 1:
            relevant_ctx_matches.extend(_DURATION_PATTERN.finditer(sent))

    bridges: List[str] = []
    seen = set()

    # Convert matching-clause durations into any differing regulation unit (e.g., 14 days -> 336 hours)
    for cm in relevant_ctx_matches:
        c_val = float(cm.group(2))
        c_unit = _norm_time_unit(cm.group(3))
        if c_unit in reg_units or (c_val, c_unit) in seen:
            continue
        seen.add((c_val, c_unit))
        if c_unit == "day" and "hour" in reg_units:
            bridges.append(f"policy {c_val:g} day{'s' if c_val != 1 else ''} = {round(c_val * 24.0, 1):g} hours")
        elif c_unit == "hour" and "day" in reg_units and c_val >= 24:
            days_eq = round(c_val / 24.0, 2)
            bridges.append(f"policy {c_val:g} hours = {days_eq:g} day{'s' if days_eq != 1 else ''}")
        elif c_unit == "year" and "month" in reg_units:
            bridges.append(f"policy {c_val:g} year{'s' if c_val != 1 else ''} = {round(c_val * 12.0, 1):g} months")
        elif c_unit == "month" and "year" in reg_units and c_val >= 12:
            yrs_eq = round(c_val / 12.0, 2)
            bridges.append(f"policy {c_val:g} months = {yrs_eq:g} year{'s' if yrs_eq != 1 else ''}")
        elif c_unit == "minute" and "hour" in reg_units and c_val >= 60:
            hrs_eq = round(c_val / 60.0, 2)
            bridges.append(f"policy {c_val:g} minutes = {hrs_eq:g} hours")
        if len(bridges) >= 3:
            break

    for rm in reg_matches:
        r_val = float(rm.group(2))
        r_unit = _norm_time_unit(rm.group(3))
        if r_unit == "hour" and r_val >= 24 and "day" in {_norm_time_unit(m.group(3)) for m in relevant_ctx_matches} - reg_units:
            days_eq = round(r_val / 24.0, 2)
            bridges.append(f"regulation {r_val:g} hours = {days_eq:g} day{'s' if days_eq != 1 else ''}")

    cadence_notes: List[str] = []
    for cm in _AT_LEAST_EVERY_PATTERN.finditer(q_txt):
        c_val = float(cm.group(1))
        c_unit = cm.group(2)
        cadence_notes.append(
            f"'at least every {c_val:g} {c_unit}' is a maximum interval (intervals <= {c_val:g} {c_unit} are more frequent and COMPLIANT; > {c_val:g} {c_unit} are less frequent and NON_COMPLIANT)"
        )
        break

    parts: List[str] = []
    if bridges:
        parts.append(f"Unit Equivalence: {'; '.join(bridges)}.")
    if cadence_notes:
        parts.append(f"Cadence Rule: {cadence_notes[0]}.")
    return " ".join(parts)


_UPPER_LIMIT_HINT_RE = re.compile(
    r"\b("
    r"(?:less|fewer|shorter)\s+than\s+\d+(?:\.\d+)?(?:\s+[a-z]+)?|"
    r"(?:under|below)\s+\d+(?:\.\d+)?\s+(?:characters?|chars?|digits?|letters?|symbols?|attempts?|retries?|sessions?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?)|"
    r"\d+(?:\.\d+)?\s+(?:characters?|chars?|digits?|letters?|symbols?|attempts?|retries?|sessions?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?)\s+or\s+(?:less|fewer|shorter)|"
    r"(?:at\s+most|no\s+more\s+than|maximum(?:\s+of)?|not\s+exceed(?:ing)?)\s+\d+(?:\.\d+)?\s+(?:characters?|chars?|digits?|letters?|symbols?|attempts?|retries?|sessions?)"
    r")\b",
    re.IGNORECASE,
)


_EXACT_LIMIT_HINT_RE = re.compile(
    r"\b("
    r"(?:only|exact(?:ly)?|strictly)\s+\d+(?:\.\d+)?\s+(?:characters?|chars?|digits?|letters?|symbols?|length|attempts?|retries?|sessions?)|"
    r"\d+(?:\.\d+)?\s+(?:characters?|chars?|digits?|letters?|symbols?|length|attempts?|retries?|sessions?)\s+only|"
    r"(?:of\s+)?\d+(?:\.\d+)?\s+(?:in\s+)?length|"
    r"length\s+(?:is|of|=|:)\s*\d+(?:\.\d+)?"
    r")\b",
    re.IGNORECASE,
)


def build_quantitative_bound_note(query_str: str) -> str:
    """Clarify strict upper-limit, maximum cap, and exact target constraints per clause before LLM evaluation."""
    notes: List[str] = []
    upper_matches = [m.group(1).strip() for m in _UPPER_LIMIT_HINT_RE.finditer(query_str or "")]
    if upper_matches:
        sample = "; ".join(dict.fromkeys(upper_matches[:2]))
        notes.append(
            f"Upper-Limit Rule: Regulation imposes a maximum cap ({sample}). "
            f"Any policy value above this cap (or any policy minimum >= cap for strict 'less than') violates the limit and MUST be marked NON_COMPLIANT."
        )
    # Check exact targets per clause so a floor phrase (including typo 'atleast') in a clause protects that clause
    exact_matches: List[str] = []
    for clause in re.split(r"(?<=[.!?;])\s+|\n+|\band\s+", query_str or "", flags=re.I):
        if re.search(r"\b(?:at\s*least|minimum|min|not\s+less\s+than|or\s+more|or\s+longer)\b", clause, re.I):
            continue
        exact_matches.extend(m.group(1).strip() for m in _EXACT_LIMIT_HINT_RE.finditer(clause))
    if exact_matches:
        sample = "; ".join(dict.fromkeys(exact_matches[:2]))
        notes.append(
            f"Exact-Match Rule: Checked statement specifies target ({sample}) without an 'at least/minimum' floor. "
            f"If the policy minimum or rule differs (e.g., 'at least 12 characters' vs '10 characters only' or '11 length'), mark NON_COMPLIANT and suggest the concrete policy adjustment."
        )
    return " ".join(notes)


def format_compliance_prompt(context_str: str, query_str: str) -> str:
    """Format the canonical compliance prompt with deterministic unit-equivalence and bound annotations."""
    clean_query = (query_str or "").strip()
    notes = [
        n for n in (
            build_temporal_normalization_note(clean_query, context_str or ""),
            build_quantitative_bound_note(clean_query),
        )
        if n
    ]
    enriched_query = f"{clean_query}\n\n{' '.join(notes)}" if notes else clean_query
    return COMPLIANCE_PROMPT_TEMPLATE.format(
        context_str=context_str,
        query_str=enriched_query,
    )


# --- Unified Regulatory Benchmarks Registry ---
# Single canonical catalog powering both Batch Regulatory Suites and Regulatory Drift Analysis.
REGULATORY_BENCHMARKS: Dict[str, Dict[str, Any]] = {
    "digital_privacy_2026": {
        "benchmark_id": "digital_privacy_2026",
        "suite_label": "Digital Privacy & Consent Omnibus (2 Clauses)",
        "drift_label": "Digital Privacy Act 2026 (30-Day Erasure)",
        "title": "Digital Privacy Act 2026 - Right to Be Forgotten & Consent",
        "category": "Data Protection & Privacy",
        "severity": "CRITICAL",
        "effective_horizon": "Q2 2026 Enforcement",
        "description": "Requires permanent deletion within 30 days of request and explicit opt-in marketing consent; forbids 12-month soft-delete archives.",
        "clauses": [
            {
                "clause_title": "Section 4.1: Right to Be Forgotten",
                "text": (
                    "Digital Privacy Act of 2026 - Section 4.1: Right to Be Forgotten\n"
                    "All businesses operating within this jurisdiction must completely and permanently delete all personal data "
                    "of a user within 30 days of receiving a deletion request. Soft-deleting or archiving user personal data "
                    "beyond 30 days is strictly prohibited and subject to civil penalties."
                ),
            },
            {
                "clause_title": "Section 4.2: Marketing Opt-in Mandate",
                "text": (
                    "Digital Privacy Act of 2026 - Section 4.2: Marketing Consent\n"
                    "Active opt-in consent is required before using consumer contact details for marketing purposes. "
                    "Pre-checked boxes or assuming consent until active opt-out are declared non-compliant."
                ),
            },
        ],
    },
    "eu_ai_act_2026": {
        "benchmark_id": "eu_ai_act_2026",
        "suite_label": "AI Governance & Transparency Directives (2 Clauses)",
        "drift_label": "EU AI Act 2026 (Algorithmic Risk Governance)",
        "title": "EU AI Act 2026 - High-Risk AI System Audits",
        "category": "Artificial Intelligence Governance",
        "severity": "HIGH",
        "effective_horizon": "Q3 2026 Enforcement",
        "description": "Mandates automated bias audits, 24-month decision logs, transparent model documentation, and human-in-the-loop oversight.",
        "clauses": [
            {
                "clause_title": "Article 14: Model Governance & Bias Testing",
                "text": (
                    "EU AI Act of 2026 - Article 14: Model Governance & Transparency\n"
                    "Organizations deploying machine learning or generative AI models must conduct bias testing, "
                    "retain decision logs for a minimum of 24 months, and provide human-in-the-loop escalation paths "
                    "for automated customer decisions."
                ),
            },
            {
                "clause_title": "Article 15: Automated Decision Transparency",
                "text": (
                    "EU AI Act of 2026 - Article 15: Explainability & Documentation\n"
                    "System architectures using autonomous predictive models must document model parameters "
                    "and feature attribution reports for end-user consumer impact assessments."
                ),
            },
        ],
    },
    "nist_csf_vendor_mfa": {
        "benchmark_id": "nist_csf_vendor_mfa",
        "suite_label": "Enterprise Cybersecurity & Supply Chain Mandates (2 Clauses)",
        "drift_label": "NIST CSF 2.0 / ISO 27001 (Vendor MFA Mandate)",
        "title": "NIST CSF 2.0 - Vendor Perimeter Multi-Factor Authentication",
        "category": "Cybersecurity & Vendor Risk",
        "severity": "MEDIUM",
        "effective_horizon": "Active Standard 2026",
        "description": "Requires hardware/app MFA and annual SOC 2 Type II or ISO 27001 attestation for all third-party vendors and contractors.",
        "clauses": [
            {
                "clause_title": "Control PR.AC-03: Supplier Multi-Factor Auth",
                "text": (
                    "NIST Cybersecurity Framework 2.0 - Control PR.AC-03\n"
                    "All third-party vendors, suppliers, and external service providers with access to corporate "
                    "environments must implement hardware or app-based multi-factor authentication (MFA) and submit "
                    "annual third-party security audit certifications."
                ),
            },
            {
                "clause_title": "Control CC6.1: Annual SOC 2 Attestation",
                "text": (
                    "ISO/IEC 27001 / SOC 2 Control CC6.1: Third-Party Assurance\n"
                    "Enterprise organizations must require annual independent SOC 2 Type II or ISO 27001 audit "
                    "certifications for all tier-1 software-as-a-service providers."
                ),
            },
        ],
    },
}


def get_drift_presets() -> Dict[str, Dict[str, Any]]:
    """Build drift monitor preset view from the unified regulatory benchmark registry."""
    presets: Dict[str, Dict[str, Any]] = {}
    for bench in REGULATORY_BENCHMARKS.values():
        combined_text = "\n\n".join(c["text"] for c in bench["clauses"])
        presets[bench["drift_label"]] = {
            "benchmark_id": bench["benchmark_id"],
            "title": bench["title"],
            "category": bench["category"],
            "severity": bench["severity"],
            "effective_horizon": bench["effective_horizon"],
            "description": bench["description"],
            "text": combined_text,
            "clauses": bench["clauses"],
        }
    return presets


def get_batch_suites() -> Dict[str, List[Dict[str, str]]]:
    """Build batch audit suite map from the unified regulatory benchmark registry."""
    return {
        bench["suite_label"]: list(bench["clauses"])
        for bench in REGULATORY_BENCHMARKS.values()
    }


# --- Document, Filename & Text Extraction Utilities ---

def sanitize_filename(filename: str) -> str:
    """Sanitize uploaded filename to prevent directory traversal and filesystem attacks."""
    basename = os.path.basename(filename)
    safe_name = re.sub(r"[^a-zA-Z0-9_\-\.]", "_", basename)
    safe_name = safe_name.lstrip(".")
    return safe_name or "uploaded_document.txt"


def format_file_size(size_bytes: int) -> str:
    """Format byte size into human-readable KB, MB, or GB."""
    if size_bytes >= 1024 * 1024 * 1024:
        return f"{round(size_bytes / (1024 * 1024 * 1024), 2)} GB"
    elif size_bytes >= 1024 * 1024:
        return f"{round(size_bytes / (1024 * 1024), 1)} MB"
    else:
        return f"{round(size_bytes / 1024, 1)} KB"


def _extract_pdf_page_list(pdf_source: Any) -> List[Tuple[int, str]]:
    """Extract ordered (1-based page_number, text) tuples from a pypdf-compatible PDF path or stream."""
    reader = pypdf.PdfReader(pdf_source)
    pages: List[Tuple[int, str]] = []
    for idx, page in enumerate(reader.pages):
        raw_page = page.extract_text()
        if raw_page and raw_page.strip():
            pages.append((idx + 1, raw_page.strip()))
    return pages


def _extract_pdf_pages(pdf_source: Any) -> str:
    """Extract clean page-delimited text from a pypdf-compatible file path or binary stream."""
    pages = _extract_pdf_page_list(pdf_source)
    if pages:
        if len(pages) == 1:
            return pages[0][1]
        return "\n\n".join(f"[Page {pg}] {txt}" for pg, txt in pages)
    return "[No readable text found in PDF. Note: Image-scanned PDFs require OCR.]"


def _decode_text_bytes(raw_bytes: bytes) -> str:
    """Decode uploaded text bytes across common encodings safely."""
    for enc in ("utf-8", "latin-1", "cp1252"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="ignore")


def extract_text_from_file(uploaded_file: Any) -> str:
    """Extract plain text from a PDF, TXT, or MD file path or Streamlit UploadedFile stream."""
    if isinstance(uploaded_file, str):
        fname = uploaded_file.lower()
        try:
            if fname.endswith(".pdf"):
                return _extract_pdf_pages(uploaded_file)
            with open(uploaded_file, "r", encoding="utf-8", errors="ignore") as f:
                return f.read()
        except Exception as err:
            return f"[Error reading {uploaded_file}: {err}]"

    fname = getattr(uploaded_file, "name", "").lower()
    try:
        uploaded_file.seek(0)
        if fname.endswith(".pdf"):
            return _extract_pdf_pages(uploaded_file)
        return _decode_text_bytes(uploaded_file.read())
    except Exception as err:
        return f"[Error extracting text from {getattr(uploaded_file, 'name', 'file')}: {err}]"


def prepare_regulatory_items(
    input_mode: str,
    raw_text: str = "",
    uploaded_files: Optional[List[Any]] = None,
    multi_file_strategy: str = "individual",
    suite_name: str = "",
) -> List[Dict[str, str]]:
    """Normalize any user input source (direct text, 1 or multiple PDFs/TXTs, or benchmark suite)
    into a uniform list of RegulatoryItem dicts for the Unified Compliance Audit Engine.
    """
    items: List[Dict[str, str]] = []

    if input_mode == "text":
        cleaned = (raw_text or "").strip()
        if not cleaned:
            return []
        # Detect multi-clause '---' separation automatically
        if "\n---\n" in cleaned or cleaned.startswith("---") or "\n---" in cleaned:
            parts = [p.strip() for p in re.split(r"\n?---+\n?", cleaned) if p.strip()]
            for i, part in enumerate(parts):
                first_line = part.split("\n")[0].strip()[:75]
                title = first_line if len(parts) == 1 else f"Clause #{i + 1}: {first_line}"
                items.append({
                    "title": title,
                    "text": part,
                    "source_type": "text",
                    "source_name": f"Direct Input ({i + 1}/{len(parts)})",
                })
        else:
            first_line = cleaned.split("\n")[0].strip()[:80]
            items.append({
                "title": first_line or "Direct Regulatory Check",
                "text": cleaned,
                "source_type": "text",
                "source_name": "Direct Text Input",
            })
        return items

    if input_mode == "files" and uploaded_files:
        extracted_docs: List[Tuple[str, str]] = []
        for uf in uploaded_files:
            name = getattr(uf, "name", "uploaded_document")
            txt = extract_text_from_file(uf).strip()
            if txt:
                extracted_docs.append((name, txt))

        if not extracted_docs:
            return []

        if len(extracted_docs) > 1 and multi_file_strategy == "merge":
            merged_sections = [
                f"=== REGULATION DOCUMENT: {name} ===\n{txt}"
                for name, txt in extracted_docs
            ]
            joined_names = ", ".join(name for name, _ in extracted_docs)
            items.append({
                "title": f"Merged Audit ({len(extracted_docs)} docs: {joined_names})"[:100],
                "text": "\n\n".join(merged_sections),
                "source_type": "merged",
                "source_name": joined_names,
            })
        else:
            for name, txt in extracted_docs:
                items.append({
                    "title": f"Document Audit: {name}",
                    "text": txt,
                    "source_type": "file",
                    "source_name": name,
                })
        return items

    if input_mode == "suite" and suite_name:
        suites = get_batch_suites()
        clauses = suites.get(suite_name, [])
        for c in clauses:
            items.append({
                "title": f"{suite_name}: {c['clause_title']}",
                "text": c["text"],
                "source_type": "suite",
                "source_name": c["clause_title"],
            })
        return items

    return items


# --- Metadata, Health Checks & Index Compatibility ---

def load_index_metadata(metadata_file: Optional[str] = None) -> Optional[dict]:
    """Read persistent index metadata JSON from local Qdrant directory."""
    path = metadata_file or os.path.join(DEFAULT_QDRANT_DB_PATH, "index_metadata.json")
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return None
    return None


def save_index_metadata(
    model_name: str,
    vector_dim: int,
    doc_count: int,
    documents: List[str],
    qdrant_db_path: Optional[str] = None,
    metadata_file: Optional[str] = None,
    collection_name: str = DEFAULT_COLLECTION_NAME,
):
    """Persist index metadata containing model ID, vector dimensions, and indexed documents."""
    db_dir = qdrant_db_path or (os.path.dirname(metadata_file) if metadata_file else DEFAULT_QDRANT_DB_PATH)
    target_file = metadata_file or os.path.join(db_dir, "index_metadata.json")
    os.makedirs(db_dir, exist_ok=True)
    meta = {
        "collection_name": collection_name,
        "embedding_model": model_name,
        "vector_dim": vector_dim,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "index_version": "2.0",
        "indexed_at": datetime.now().isoformat(),
        "document_count": doc_count,
        "documents": documents,
    }
    with open(target_file, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def validate_ollama_url(base_url: str) -> Tuple[bool, str]:
    """Ensure configured Ollama endpoint uses a valid http/https scheme and host."""
    raw = str(base_url or "").strip()
    if not raw or any(ch.isspace() for ch in raw):
        return False, "Ollama URL cannot be empty or contain whitespace."
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return False, f"Invalid Ollama URL scheme/host: '{raw}' (expected http:// or https://)."
    return True, "Valid endpoint"


def probe_ollama_status(base_url: str, model_name: str) -> Tuple[bool, bool, List[str]]:
    """Check if local Ollama server is reachable and if the requested model is installed."""
    ok, _ = validate_ollama_url(base_url)
    if not ok:
        return False, False, []
    try:
        url = f"{base_url.rstrip('/')}/api/tags"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=3) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            models = [m.get("name", "") for m in data.get("models", [])]
            model_installed = any(
                model_name.lower() == m.lower()
                or model_name.lower() == m.split(":")[0].lower()
                or m.lower().startswith(model_name.lower())
                for m in models
            )
            return True, model_installed, models
    except Exception:
        return False, False, []


def load_embedding_model_uncached(
    model_name: str,
) -> Tuple[Optional[HuggingFaceEmbedding], Optional[int], Optional[str]]:
    """Initialize and probe a local HuggingFace embedding model."""
    try:
        embed_model = HuggingFaceEmbedding(model_name=model_name)
        test_vec = embed_model.get_text_embedding("Compliance health check probe")
        if (
            not test_vec
            or not isinstance(test_vec, list)
            or not all(isinstance(x, (float, int)) for x in test_vec)
        ):
            return None, None, "Embedding model produced empty or non-numeric output."
        return embed_model, len(test_vec), None
    except Exception as err:
        return None, None, str(err)


def probe_qdrant_status(
    client: qdrant_client.QdrantClient,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Tuple[int, Optional[int]]:
    """Inspect local Qdrant collection for point count and vector dimensionality."""
    try:
        collection_info = client.get_collection(collection_name=collection_name)
        points_count = collection_info.points_count or 0
        vector_size = None
        if hasattr(collection_info.config, "params") and hasattr(collection_info.config.params, "vectors"):
            vectors_param = collection_info.config.params.vectors
            if hasattr(vectors_param, "size"):
                vector_size = vectors_param.size
            elif isinstance(vectors_param, dict) and "size" in vectors_param:
                vector_size = vectors_param["size"]
        return points_count, vector_size
    except Exception:
        return 0, None


def verify_index_compatibility(
    points_count: int,
    vector_size: Optional[int],
    selected_embed_model: str,
    expected_dim: Optional[int],
    metadata_file: Optional[str] = None,
) -> Tuple[bool, str, Optional[dict]]:
    """Verify stored Qdrant vectors match the active embedding model and vector dimensions."""
    if points_count == 0:
        return False, "Qdrant index is empty. Please click 'Rebuild Vector Index' to index policy files.", None

    meta = load_index_metadata(metadata_file=metadata_file)
    if meta is None:
        if vector_size is not None and expected_dim is not None and vector_size != expected_dim:
            return (
                False,
                f"Vector dimension mismatch: Index has {vector_size}-dim vectors, "
                f"but selected embedding model produces {expected_dim}-dim vectors. Rebuild required.",
                None,
            )
        return True, "Index active (legacy metadata)", None

    indexed_model = meta.get("embedding_model")
    indexed_dim = meta.get("vector_dim")

    if indexed_model and indexed_model.lower() != selected_embed_model.lower():
        return (
            False,
            f"Embedding model mismatch: Index built with '{indexed_model}', "
            f"active model is '{selected_embed_model}'. Rebuild index to align semantic space.",
            meta,
        )

    if expected_dim is not None and indexed_dim is not None and indexed_dim != expected_dim:
        return (
            False,
            f"Vector dimension mismatch: Index ({indexed_dim}) != Model ({expected_dim}). Rebuild required.",
            meta,
        )

    return True, "Index compatible and active", meta


def safe_reset_collection(
    client: qdrant_client.QdrantClient,
    collection_name: str,
    qdrant_db_path: str = DEFAULT_QDRANT_DB_PATH,
):
    """Safely release Windows SQLite handles and reset a Qdrant local collection."""
    if hasattr(client, "_client") and hasattr(client._client, "collections"):
        coll = client._client.collections.get(collection_name)
        if coll is not None:
            if hasattr(coll, "close"):
                try:
                    coll.close()
                except Exception as err:
                    logger.debug("Qdrant collection close warning: %s", err)
            client._client.collections.pop(collection_name, None)
    try:
        client.delete_collection(collection_name=collection_name)
    except Exception as err:
        logger.debug("Qdrant delete_collection skipped: %s", err)

    coll_dir = os.path.join(qdrant_db_path, "collection", collection_name)
    if os.path.exists(coll_dir):
        try:
            shutil.rmtree(coll_dir, ignore_errors=True)
        except Exception as err:
            logger.debug("Qdrant collection cleanup warning: %s", err)


# --- Intelligent Policy Retrieval Engine ---

def _extract_keyword_sequence(text: str) -> List[str]:
    """Extract ordered normalized alphanumeric & numeric tokens excluding stopwords."""
    tokens = re.findall(r"[a-z0-9]{2,}", text.lower())
    return [t for t in tokens if t not in STOPWORDS]


def _extract_keywords(text: str) -> set[str]:
    """Extract normalized alphanumeric & numeric tokens excluding legal/English stopwords."""
    return set(_extract_keyword_sequence(text))


def _compact_decorative_dividers(text: str) -> str:
    """Strip standalone decorative border lines (e.g., Unicode/ASCII dividers) without altering policy content."""
    cleaned = re.sub(r"(?m)^[ \t]*[─═━\-_=]{6,}[ \t]*\r?\n?", "", str(text or ""))
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


class PolicyRetrievalEngine:
    """Full-corpus semantic retrieval combined with lexical compliance term boosting.

    Solves two critical failure modes:
    1. Eliminates Top-K blind spots by scanning every indexed policy chunk.
    2. Prioritizes chunks containing exact quantitative constraints (e.g. '30 days', '12 months',
       'MFA', 'soft-deleted') so tight LLM context windows receive the highest-value clauses first.
    """

    @staticmethod
    def ingest_policies(
        policies_dir: str,
        qdrant_client_inst: qdrant_client.QdrantClient,
        collection_name: str,
        embed_model: HuggingFaceEmbedding,
        embed_model_name: str,
        vec_dim: int,
        llm_model_inst: Optional[Ollama] = None,
        qdrant_db_path: str = DEFAULT_QDRANT_DB_PATH,
        metadata_file: Optional[str] = None,
    ) -> Tuple[int, List[str]]:
        """Chunk internal policies at 512/64 tokens, embed locally, and persist to Qdrant."""
        if not os.path.exists(policies_dir):
            raise ValueError(f"Policies directory '{policies_dir}' does not exist.")

        candidate_files = [f for f in sorted(os.listdir(policies_dir)) if f.lower().endswith((".txt", ".md", ".pdf"))]
        valid_files = [
            f for f in candidate_files
            if os.path.isfile(os.path.join(policies_dir, f)) and os.path.getsize(os.path.join(policies_dir, f)) > 0
        ]
        if not valid_files:
            raise ValueError("The policies directory contains no valid, readable .txt, .md, or .pdf files.")

        splitter = SentenceSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
        Settings.embed_model = embed_model
        Settings.node_parser = splitter
        if llm_model_inst is not None:
            Settings.llm = llm_model_inst

        _excl_embed = ["file_path", "source_type", "page_label"]
        _excl_llm = ["file_path", "file_name", "page_number", "page_label", "source_type", "_hybrid_score", "_matched_terms"]

        documents: List[Document] = []
        skipped_errors: List[str] = []
        for fname in valid_files:
            fp = os.path.join(policies_dir, fname)
            abs_fp = os.path.abspath(fp)
            if fname.lower().endswith(".pdf"):
                try:
                    page_tuples = _extract_pdf_page_list(fp)
                except Exception as pdf_err:
                    skipped_errors.append(f"{fname}: [Error extracting text from {fname}: {pdf_err}]")
                    continue
                if not page_tuples:
                    skipped_errors.append(f"{fname}: [No readable text found in PDF. Note: Image-scanned PDFs require OCR.]")
                    continue
                for pg_num, pg_text in page_tuples:
                    documents.append(
                        Document(
                            text=_compact_decorative_dividers(pg_text),
                            metadata={
                                "file_name": fname,
                                "file_path": abs_fp,
                                "page_number": pg_num,
                                "page_label": str(pg_num),
                                "source_type": "pdf",
                            },
                            excluded_embed_metadata_keys=_excl_embed,
                            excluded_llm_metadata_keys=_excl_llm,
                        )
                    )
            else:
                extracted = _compact_decorative_dividers(extract_text_from_file(fp))
                if (
                    not extracted
                    or extracted.startswith("[No readable text found")
                    or extracted.startswith("[Error reading")
                    or extracted.startswith("[Error extracting")
                ):
                    skipped_errors.append(f"{fname}: {extracted or 'Empty text'}")
                    continue
                documents.append(
                    Document(
                        text=extracted,
                        metadata={"file_name": fname, "file_path": abs_fp},
                        excluded_embed_metadata_keys=_excl_embed,
                        excluded_llm_metadata_keys=_excl_llm,
                    )
                )

        if not documents:
            detail = "; ".join(skipped_errors) if skipped_errors else "No extractable text found in policy documents."
            raise ValueError(f"Ingestion failed — {detail}")

        nodes = splitter.get_nodes_from_documents(documents)
        ingested_files = list(dict.fromkeys(doc.metadata["file_name"] for doc in documents))

        safe_reset_collection(qdrant_client_inst, collection_name, qdrant_db_path=qdrant_db_path)
        vector_store = QdrantVectorStore(client=qdrant_client_inst, collection_name=collection_name)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)

        VectorStoreIndex(
            nodes=nodes,
            storage_context=storage_context,
            show_progress=False,
        )

        save_index_metadata(
            model_name=embed_model_name,
            vector_dim=vec_dim or 384,
            doc_count=len(ingested_files),
            documents=ingested_files,
            qdrant_db_path=qdrant_db_path,
            metadata_file=metadata_file,
            collection_name=collection_name,
        )
        return len(nodes), ingested_files

    @staticmethod
    def retrieve_and_rank(
        index: VectorStoreIndex,
        query_text: str,
        total_points: int,
        top_k_override: Optional[int] = None,
    ) -> Tuple[List[Any], Dict[str, Any]]:
        """Retrieve all indexed chunks from Qdrant and rank via hybrid semantic + lexical score."""
        effective_k = top_k_override if (top_k_override and top_k_override > 0) else max(total_points, 100)
        retriever = index.as_retriever(similarity_top_k=effective_k)
        raw_nodes = retriever.retrieve(query_text)

        query_seq = _extract_keyword_sequence(query_text)
        query_terms = set(query_seq)
        query_bigrams = {(query_seq[i], query_seq[i + 1]) for i in range(len(query_seq) - 1)}

        # Pre-compute chunk tokens and corpus document frequencies for IDF weighting
        node_payloads = []
        df_counts: Dict[str, int] = {}
        for node_with_score in raw_nodes:
            content = node_with_score.get_content() if hasattr(node_with_score, "get_content") else str(node_with_score)
            seq = _extract_keyword_sequence(content)
            terms = set(seq)
            bigrams = {(seq[i], seq[i + 1]) for i in range(len(seq) - 1)}
            for t in terms:
                df_counts[t] = df_counts.get(t, 0) + 1
            node_payloads.append((node_with_score, terms, bigrams))

        num_docs = max(len(raw_nodes), 1)
        term_weights = {
            t: (math.log((num_docs + 1.0) / (df_counts.get(t, 0) + 1.0)) + 1.0) * (1.25 if any(c.isdigit() for c in t) else 1.0)
            for t in query_terms
        }
        total_q_weight = sum(term_weights.values()) or 1.0

        ranked_entries = []
        unique_docs = set()

        for node_with_score, chunk_terms, chunk_bigrams in node_payloads:
            sem_score = float(getattr(node_with_score, "score", 0.0) or 0.0)
            matched = sorted(query_terms.intersection(chunk_terms), key=lambda t: term_weights.get(t, 1.0), reverse=True)
            lex_idf = (sum(term_weights.get(t, 1.0) for t in matched) / total_q_weight) if query_terms else 0.0
            bigram_ratio = (len(query_bigrams.intersection(chunk_bigrams)) / len(query_bigrams)) if query_bigrams else 0.0
            lex_combined = min((0.8 * min(lex_idf * 1.85, 1.0)) + (0.2 * min(bigram_ratio * 2.5, 1.0)), 1.0)
            hybrid_score = (0.72 * sem_score) + (0.28 * lex_combined)

            inner = getattr(node_with_score, "node", node_with_score)
            meta = getattr(inner, "metadata", None)
            if not isinstance(meta, dict):
                meta = {}
            doc_name = meta.get("file_name", "Unknown Policy")
            unique_docs.add(doc_name)

            # Store hybrid telemetry inside node metadata (works reliably on Pydantic NodeWithScore)
            hyb_val = round(hybrid_score, 4)
            matched_val = matched[:8]
            meta["_hybrid_score"] = hyb_val
            meta["_matched_terms"] = matched_val
            try:
                setattr(node_with_score, "hybrid_score", hyb_val)
                setattr(node_with_score, "matched_terms", matched_val)
            except Exception:
                pass

            ranked_entries.append((hybrid_score, node_with_score))

        ranked_entries.sort(key=lambda pair: pair[0], reverse=True)
        sorted_nodes = [pair[1] for pair in ranked_entries]

        retrieval_stats = {
            "chunks_examined": len(sorted_nodes),
            "total_indexed_points": total_points,
            "unique_documents_scanned": sorted(unique_docs),
            "corpus_coverage_pct": round((len(sorted_nodes) / max(total_points, 1)) * 100, 1) if total_points else 100.0,
        }
        return sorted_nodes, retrieval_stats

    @staticmethod
    def format_attributed_context_with_stats(
        nodes: List[Any],
        max_chars: int = DEFAULT_CONTEXT_MAX_CHARS,
    ) -> Tuple[str, int, bool]:
        """Assemble retrieved chunks with [Source: filename] headers and report true context inclusion."""
        sections: List[str] = []
        used_chars = 0
        included = 0

        for idx, n in enumerate(nodes):
            meta = getattr(getattr(n, "node", n), "metadata", {}) or {}
            doc_name = meta.get("file_name", f"Policy_Chunk_{idx + 1}")
            page_num = meta.get("page_number") or meta.get("page_label")
            header = f"[Source: {doc_name} | Page {page_num}]" if page_num else f"[Source: {doc_name}]"
            content = _compact_decorative_dividers(
                n.get_content() if hasattr(n, "get_content") else str(n)
            )
            block = f"{header}\n{content}"
            if used_chars + len(block) > max_chars and sections:
                break
            sections.append(block)
            used_chars += len(block) + 2
            included += 1

        truncated = included < len(nodes)
        return "\n\n".join(sections), included, truncated

    @staticmethod
    def format_attributed_context(
        nodes: List[Any],
        max_chars: int = DEFAULT_CONTEXT_MAX_CHARS,
    ) -> str:
        """Assemble retrieved chunks with explicit [Source: filename] attributions while respecting context budget."""
        context_str, _, _ = PolicyRetrievalEngine.format_attributed_context_with_stats(nodes, max_chars=max_chars)
        return context_str


# --- Evidence-Based Compliance Analysis & Citation Verification ---

def clean_and_parse_json(text_response: str, regulation_text: Optional[str] = None) -> dict:
    """Isolate, clean, and normalize structured JSON compliance verdicts from local LLMs."""
    if not text_response or not text_response.strip():
        return {
            "status": "INSUFFICIENT_EVIDENCE",
            "reason": "Model returned an empty response.",
            "findings": [],
            "recommended_action": "None",
            "limitations": "Model response could not be parsed.",
        }

    cleaned = text_response.strip()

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
            "raw_output": text_response,
        }

    status = str(data.get("status", "")).strip().upper()
    if "NON_COMPLIANT" in status or "NON-COMPLIANT" in status:
        data["status"] = "NON_COMPLIANT"
    elif "COMPLIANT" in status:
        data["status"] = "COMPLIANT"
    elif "INSUFFICIENT" in status:
        data["status"] = "INSUFFICIENT_EVIDENCE"
    else:
        data["status"] = "INSUFFICIENT_EVIDENCE"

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
                "confidence_assessment": "Standard automated analysis",
            })
    data["findings"] = findings

    data.setdefault("reason", "Compliance audit analysis complete.")
    data.setdefault("recommended_action", "None")
    data.setdefault("limitations", "Automated compliance screening; requires legal counsel verification.")
    return consolidate_compliance_verdict(data, regulation_text=regulation_text)


_VERDICT_UNIT_SECS = {
    "minute": 60.0,
    "hour": 3600.0,
    "day": 86400.0,
    "week": 604800.0,
    "month": 2628000.0,
    "year": 31536000.0,
}

_NON_COMPLIANT_DISC_RE = re.compile(
    r"\b("
    r"non[-_\s]?compliant|violat(?:e|es|ed|ing|ion)|contradict(?:s|ed|ing|ion)?|"
    r"prohibit(?:ed|s)?|impermissible|falls?\s+short|fails?\s+to\s+(?:meet|comply|satisfy|enforce)|"
    r"does\s+not\s+(?:meet|comply|satisfy|permit|allow|match)|do\s+not\s+(?:meet|comply|satisfy|match)|"
    r"doesn't\s+match|mismatch(?:es)?|conflicts?\s+with|conflicting\s+rule|"
    r"exceeds\s+(?:the\s+)?(?:regulation(?:'s)?|required|allowed|permitted|specified|maximum)\s*(?:scope|limit|cap|value|threshold|length|frame|hours?|days?)|"
    r"only\s+applies\s+to|exempt\s+from|unencrypted|inadequate|below\s+(?:the\s+)?minimum"
    r")\b",
    re.IGNORECASE,
)
_INSUFFICIENT_DISC_RE = re.compile(
    r"\b("
    r"insufficient(?:\s+evidence)?|does\s+not\s+address|not\s+addressed|"
    r"no\s+(?:policy\s+)?(?:provision|clause|mention|data|details|information)|"
    r"not\s+(?:mentioned|covered|specified|present)|unrelated\s+to"
    r")\b",
    re.IGNORECASE,
)
_COMPLIANT_DISC_RE = re.compile(
    r"\b(meets?\s+(?:or\s+exceeds\s+)?(?:the\s+)?requirement|complies|compliant|satisfies|"
    r"aligns?\s+with|aligned\s+with|matches(?:\s+(?:the\s+)?(?:regulation|requirement|rule|policy))?|"
    r"exact\s+match|same\s+(?:requirement|meaning|as)|equivalent(?:\s+to)?|"
    r"more\s+frequent\s+than|stronger\s+than|no\s+(?:discrepancy|violation|conflict|gap|mismatch))\b",
    re.IGNORECASE,
)
_MIN_FLOOR_PROV_RE = re.compile(
    r"\b(?:retained|archived|stored|kept|preserved|advance\s+notice)?\s*"
    r"(?:for\s+)?(?:at\s*least|a\s+minimum\s+of|minimum)\s+(?!every\b)(\d+(?:\.\d+)?)\s+"
    r"(minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|yrs?)\b",
    re.IGNORECASE,
)
_MAX_CEILING_PROV_RE = re.compile(
    r"\b(?:within|no\s+more\s+than|at\s*most|not\s+exceed(?:ing)?|maximum(?:\s+of)?|at\s*least\s+every)\s+"
    r"(\d+(?:\.\d+)?)\s+(minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|yrs?)\b",
    re.IGNORECASE,
)


def _normalize_verdict_label(raw_status: Any) -> Optional[str]:
    """Normalize arbitrary verdict text into canonical 3-way status enum or None."""
    if raw_status is None:
        return None
    s = str(raw_status).strip().upper()
    if not s:
        return None
    if "NON_COMPLIANT" in s or "NON-COMPLIANT" in s or "NON COMPLIANT" in s:
        return "NON_COMPLIANT"
    if "INSUFFICIENT" in s:
        return "INSUFFICIENT_EVIDENCE"
    if "COMPLIANT" in s:
        return "COMPLIANT"
    return None


_SCALAR_UNIT_PATTERN = (
    r"(characters?|chars?|digits?|letters?|symbols?|length|words?|"
    r"attempts?|retries?|sessions?|bits?|bytes?|kb|mb|gb)"
)
_SCALAR_UNIT_FAMILY = {
    "character": "length", "characters": "length", "char": "length", "chars": "length",
    "digit": "length", "digits": "length", "letter": "length", "letters": "length",
    "symbol": "length", "symbols": "length", "length": "length",
    "word": "word", "words": "word",
    "attempt": "attempt", "attempts": "attempt", "retry": "attempt", "retries": "attempt",
    "session": "session", "sessions": "session",
    "bit": "bit", "bits": "bit", "byte": "byte", "bytes": "byte",
    "kb": "kb", "mb": "mb", "gb": "gb",
}
_SCALAR_BOUND_RULES = (
    # (pattern, kind, strict, family_override_or_None)
    (re.compile(rf"\b(?:minimum|min)\s+length\s+(?:of\s+)?(\d+(?:\.\d+)?)(?:[-\s]*{_SCALAR_UNIT_PATTERN})?\b", re.I), "min", False, "length"),
    (re.compile(rf"\b(?:maximum|max)\s+length\s+(?:of\s+)?(\d+(?:\.\d+)?)(?:[-\s]*{_SCALAR_UNIT_PATTERN})?\b", re.I), "max", False, "length"),
    (re.compile(rf"\blength\s+(?:is\s+|of\s+|=\s*|:\s*)(\d+(?:\.\d+)?)(?:[-\s]*{_SCALAR_UNIT_PATTERN})?\b", re.I), "exact", False, "length"),
    (re.compile(rf"\b(?:only|exact(?:ly)?|strictly)\s+(\d+(?:\.\d+)?)[-\s]*{_SCALAR_UNIT_PATTERN}\b", re.I), "exact", False, None),
    (re.compile(rf"\b(\d+(?:\.\d+)?)[-\s]*{_SCALAR_UNIT_PATTERN}\s+only\b", re.I), "exact", False, None),
    (re.compile(rf"\b(?:at\s*least|minimum(?:\s+of)?|min(?:imum)?|not\s+less\s+than|no\s+fewer\s+than|>=)\s*(\d+(?:\.\d+)?)[-\s]*(?:in\s+)?{_SCALAR_UNIT_PATTERN}\b", re.I), "min", False, None),
    (re.compile(rf"\b(\d+(?:\.\d+)?)[-\s]*{_SCALAR_UNIT_PATTERN}\s+or\s+(?:more|longer|greater|higher)\b", re.I), "min", False, None),
    (re.compile(rf"\b(?:more\s+than|greater\s+than|exceeding|>)\s*(\d+(?:\.\d+)?)[-\s]*{_SCALAR_UNIT_PATTERN}\b", re.I), "min", True, None),
    (re.compile(rf"\b(?:at\s*most|no\s+more\s+than|not\s+exceed(?:ing)?|maximum(?:\s+of)?|max(?:imum)?|up\s*to|capped\s+at|<=)\s*(\d+(?:\.\d+)?)[-\s]*(?:in\s+)?{_SCALAR_UNIT_PATTERN}\b", re.I), "max", False, None),
    (re.compile(rf"\b(\d+(?:\.\d+)?)[-\s]*{_SCALAR_UNIT_PATTERN}\s+or\s+(?:less|fewer|shorter)\b", re.I), "max", False, None),
    (re.compile(rf"\b(?:less\s+than|fewer\s+than|shorter\s+than|under|below|<)\s*(\d+(?:\.\d+)?)[-\s]*{_SCALAR_UNIT_PATTERN}\b", re.I), "max", True, None),
)
_BARE_LESS_THAN_RE = re.compile(r"\b(?:less|fewer|shorter)\s+than\s+(\d+(?:\.\d+)?)\b", re.I)
_PLAIN_SCALAR_RE = re.compile(rf"\b(\d+(?:\.\d+)?)[-\s]*(?:in\s+)?{_SCALAR_UNIT_PATTERN}\b", re.I)


def _extract_scalar_intervals(
    text: str,
    default_plain_kind: str = "exact",
) -> Dict[str, Tuple[float, bool, float, bool]]:
    """Parse numeric [low, high] intervals per normalized scalar unit family."""
    if not text:
        return {}

    bounds: Dict[str, List[Tuple[str, float, bool]]] = {}
    covered_spans: List[Tuple[int, int]] = []

    def _add(fam: str, kind: str, val: float, strict: bool) -> None:
        bounds.setdefault(fam, []).append((kind, val, strict))

    for pat, kind, strict, fam_override in _SCALAR_BOUND_RULES:
        for m in pat.finditer(text):
            if any(s <= m.start() < e for s, e in covered_spans):
                continue
            fam = fam_override or (_SCALAR_UNIT_FAMILY.get((m.group(2) or "").lower()) if m.lastindex and m.lastindex >= 2 else None)
            if fam:
                covered_spans.append((m.start(), m.end()))
                _add(fam, kind, float(m.group(1)), strict)

    # Support compound constraints like "10 digits or less than 10" sharing a single unit family
    if len(bounds) == 1:
        sole_fam = next(iter(bounds))
        for m in _BARE_LESS_THAN_RE.finditer(text):
            if not any(s <= m.start() < e for s, e in covered_spans):
                covered_spans.append((m.start(), m.end()))
                _add(sole_fam, "max", float(m.group(1)), True)

    for m in _PLAIN_SCALAR_RE.finditer(text):
        if any(s <= m.start() < e and m.end() <= e for s, e in covered_spans):
            continue
        fam = _SCALAR_UNIT_FAMILY.get(m.group(2).lower())
        if fam:
            _add(fam, default_plain_kind, float(m.group(1)), False)

    intervals: Dict[str, Tuple[float, bool, float, bool]] = {}
    for fam, items in bounds.items():
        low, ls = float("-inf"), False
        high, hs = float("inf"), False
        for kind, val, strict in items:
            if kind in ("min", "exact"):
                if val > low or (val == low and strict and not ls):
                    low, ls = val, strict
            if kind in ("max", "exact"):
                if val < high or (val == high and strict and not hs):
                    high, hs = val, strict
        intervals[fam] = (low, ls, high, hs)
    return intervals


def _scalar_intervals_violate(
    pol_iv: Tuple[float, bool, float, bool],
    reg_iv: Tuple[float, bool, float, bool],
) -> bool:
    """Return True iff policy scalar interval guarantees values outside allowed regulatory range."""
    p_low, p_ls, p_high, p_hs = pol_iv
    r_low, r_ls, r_high, r_hs = reg_iv
    if r_high < float("inf"):
        if p_low > r_high or (p_low == r_high and r_hs and not p_ls):
            return True
        if p_high < float("inf") and (p_high > r_high or (p_high == r_high and r_hs and not p_hs)):
            return True
    if r_low > float("-inf"):
        if p_low > float("-inf") and (p_low < r_low or (p_low == r_low and r_ls and not p_ls)):
            return True
        if p_high < float("inf") and (p_high < r_low or (p_high == r_low and r_ls and not p_hs)):
            return True
    return False


_TOPIC_UNIT_IGNORE = frozenset(_SCALAR_UNIT_FAMILY.keys()) | {
    "minute", "minutes", "min", "mins", "hour", "hours", "hr", "hrs",
    "day", "days", "week", "weeks", "month", "months", "year", "years", "yr", "yrs",
}


def _collect_matching_reg_clauses(finding: dict, regulation_text: Optional[str]) -> List[str]:
    """Gather relevant regulatory clauses without cross-mixing multi-clause constraints."""
    clauses: List[str] = []
    prov = str(finding.get("regulatory_provision") or "").strip()
    if prov:
        clauses.append(prov)

    prov_has_quant = bool(
        prov and (
            _extract_scalar_intervals(prov, default_plain_kind="min")
            or _DURATION_PATTERN.search(prov)
            or re.search(r"\baes[-\s]*(128|192|256)\b", prov, re.I)
        )
    )
    if prov_has_quant:
        return clauses

    if regulation_text:
        q_tokens = _extract_keywords(str(finding.get("exact_quotation") or "") + " " + prov) - _TOPIC_UNIT_IGNORE
        parts = [c.strip() for c in re.split(r"(?<=[.!?;])\s+|\n+", regulation_text) if c.strip()]
        if len(parts) == 1:
            clauses.append(parts[0])
        else:
            for part in parts:
                p_tokens = _extract_keywords(part) - _TOPIC_UNIT_IGNORE
                if not q_tokens or len(q_tokens & p_tokens) >= 1:
                    clauses.append(part)

    disc = str(finding.get("discrepancy") or "")
    reg_attr = re.search(
        r"(?:while|whereas|but)\s+(?:the\s+)?regulation\s+(?:specifies|states|requires|mandates|demands|allows|sets|caps|limits)\s+([^.?!]+)",
        disc,
        re.I,
    )
    if reg_attr:
        clauses.append(reg_attr.group(1).strip())
    return clauses


def _find_quantitative_conflict_detail(
    finding: dict,
    regulation_text: Optional[str] = None,
) -> Optional[str]:
    """Return conflicting regulatory clause string if policy quote violates a quantitative rule, else None."""
    quote = str(finding.get("exact_quotation") or "").strip()
    prov = str(finding.get("regulatory_provision") or "").strip()
    if not quote or quote.lower() in ("none", "n/a") or (not prov and not regulation_text):
        return None

    reg_clauses = _collect_matching_reg_clauses(finding, regulation_text)
    if not reg_clauses:
        return None

    # 1. Scalar count/length bounds (e.g., characters, digits, length, attempts, bytes)
    p_scalar = _extract_scalar_intervals(quote, default_plain_kind="exact")
    if p_scalar:
        for rc in reg_clauses:
            r_scalar = _extract_scalar_intervals(rc, default_plain_kind="exact")
            for fam, p_iv in p_scalar.items():
                if fam in r_scalar and _scalar_intervals_violate(p_iv, r_scalar[fam]):
                    return rc

    for rc in reg_clauses:
        # 2. AES cipher strength check (e.g., policy AES-128 vs regulation AES-256)
        p_aes = re.findall(r"\baes[-\s]*(128|192|256)\b", quote, re.I)
        r_aes = re.findall(r"\baes[-\s]*(128|192|256)\b", rc, re.I)
        if len(p_aes) == 1 and len(r_aes) == 1 and int(p_aes[0]) < int(r_aes[0]):
            return rc

        # 3. Unambiguous 1-duration-to-1-duration time bound comparison
        q_durs = list(_DURATION_PATTERN.finditer(quote))
        r_durs = list(_DURATION_PATTERN.finditer(rc))
        if len(q_durs) != 1 or len(r_durs) != 1:
            continue

        q_val = float(q_durs[0].group(2))
        q_unit = _norm_time_unit(q_durs[0].group(3))
        r_val = float(r_durs[0].group(2))
        r_unit = _norm_time_unit(r_durs[0].group(3))
        q_secs = q_val * _VERDICT_UNIT_SECS[q_unit]
        r_secs = r_val * _VERDICT_UNIT_SECS[r_unit]

        has_min_floor = bool(_MIN_FLOOR_PROV_RE.search(rc))
        has_max_ceil = bool(_MAX_CEILING_PROV_RE.search(rc))
        if has_min_floor and not has_max_ceil:
            if q_secs < r_secs:
                return rc
        elif has_max_ceil and not has_min_floor:
            if q_secs > r_secs and not (q_val == r_val and q_unit == r_unit):
                return rc
    return None


def _detect_quantitative_finding_violation(finding: dict, regulation_text: Optional[str] = None) -> Optional[str]:
    """Check scalar count/length bounds, duration bounds & AES cipher strength between quote and regulation."""
    return "NON_COMPLIANT" if _find_quantitative_conflict_detail(finding, regulation_text=regulation_text) else None


_NO_ACTION_PHRASE_RE = re.compile(
    r"\b(no\s+(?:action|further\s+action|changes?)|none\s+required|already\s+(?:meets|complies|satisfies|exceeds|aligned)|"
    r"meets?\s+(?:and\s+exceeds\s+)?(?:the\s+)?(?:requirement|policy|rule)|"
    r"is\s+compliant|are\s+compliant|thus\s+compliant|remains?\s+compliant|"
    r"no\s+(?:violation|discrepancy|conflict|mismatch)s?\s+(?:found|detected)|"
    r"(?:policy|it)\s+aligns?\s+with|(?:policy|clause)\s+matches)\b",
    re.IGNORECASE,
)


def _is_non_breach_action(text: Any) -> bool:
    s = str(text or "").strip()
    if not s or s.lower() in ("none", "n/a", "null"):
        return True
    if _NON_COMPLIANT_DISC_RE.search(s.lower()) and not _NO_ACTION_PHRASE_RE.search(s):
        return False
    return bool(_NO_ACTION_PHRASE_RE.search(s))


def _disc_explicitly_compliant(disc_low: str) -> bool:
    """True when finding discrepancy clearly confirms compliance without negative match qualifiers."""
    if not disc_low:
        return False
    if _NON_COMPLIANT_DISC_RE.search(disc_low):
        return False
    if re.search(r"\b(?:does\s+not|do\s+not|doesn't|not|never|no)\s+match\b", disc_low):
        return False
    return bool(_COMPLIANT_DISC_RE.search(disc_low))


def _is_false_length_unit_quibble(
    finding: dict,
    regulation_text: Optional[str] = None,
) -> bool:
    """Detect when LLM wrongly rejects equivalent length units ('12 length' vs '12 characters') with identical floors."""
    quote = str(finding.get("exact_quotation") or "").strip()
    disc = str(finding.get("discrepancy") or "")
    if not quote or not re.search(
        r"\b(?:unit\s+mismatch|not\s+explicitly\s+defined\s+as\s+['\"]?(?:characters?|letters?|digits?|length)['\"]?|remove\s+['\"]?at\s+least)\b",
        disc,
        re.I,
    ):
        return False
    p_scalar = _extract_scalar_intervals(quote, default_plain_kind="exact")
    p_len = p_scalar.get("length")
    if not p_len:
        return False
    for rc in _collect_matching_reg_clauses(finding, regulation_text):
        r_len = _extract_scalar_intervals(rc, default_plain_kind="exact").get("length")
        if r_len and (p_len == r_len or (p_len[0] >= r_len[0] and r_len[2] == float("inf"))):
            return True
    return False


def _synchronize_verdict_consistency(
    structured_res: dict,
    findings: List[Any],
    final_status: str,
    raw_status: str,
    quant_conflicts: List[str],
    regulation_text: Optional[str] = None,
) -> None:
    """Guarantee Verdict, Supporting Evidence, and Suggested Actions never contradict each other."""
    reg_preview = (str(regulation_text or "").strip().splitlines()[0][:140] if regulation_text and regulation_text.strip() else "")

    # Ensure COMPLIANT findings never carry conflicting/remediation text even inside mixed NON_COMPLIANT audits
    for f in findings:
        if isinstance(f, dict) and f.get("clause_status") == "COMPLIANT":
            act_c = str(f.get("recommended_action") or "").strip()
            if act_c and not _is_non_breach_action(act_c):
                f["recommended_action"] = "None"

    if final_status == "NON_COMPLIANT":
        nc_discs: List[str] = []
        nc_actions: List[str] = []
        has_compliant_finding = any(isinstance(f, dict) and f.get("clause_status") == "COMPLIANT" for f in findings)
        for f in findings:
            if not isinstance(f, dict):
                continue
            if f.get("clause_status") != "NON_COMPLIANT":
                continue
            src_doc = str(f.get("source_document") or "internal policy").strip()
            prov = str(f.get("regulatory_provision") or reg_preview or "the checked rule").strip()
            quote = str(f.get("exact_quotation") or "").strip()
            disc = str(f.get("discrepancy") or "").strip()
            disc_low = disc.lower()

            if (not disc) or _is_non_breach_action(disc) or _disc_explicitly_compliant(disc_low):
                q_short = quote[:140] + ("..." if len(quote) > 140 else "")
                target_desc = quant_conflicts[0][:140] if quant_conflicts else prov[:140]
                disc = (
                    f"[Policy Conflict] Cited clause in {src_doc} (\"{q_short}\") does not match "
                    f"the checked requirement (\"{target_desc}\")."
                    if q_short and q_short.lower() not in ("none", "n/a")
                    else f"[Policy Conflict] Internal policy in {src_doc} conflicts with {prov}."
                )
                f["discrepancy"] = disc
            nc_discs.append(disc)

            act = str(f.get("recommended_action") or "").strip()
            if _is_non_breach_action(act):
                target_rule = (quant_conflicts[0][:120] if quant_conflicts else prov[:120]).strip()
                act = f"Update the conflicting rule in {src_doc} so it aligns with: {target_rule}."
                f["recommended_action"] = act
            nc_actions.append(act)

        reason = str(structured_res.get("reason") or "").strip()
        reason_low = reason.lower()
        mixed_balanced_summary = (
            has_compliant_finding
            and bool(nc_discs)
            and raw_status == "NON_COMPLIANT"
            and not re.search(r"\b(?:no\s+(?:action|changes?)|is\s+compliant|thus\s+compliant)\b", reason_low)
            and bool(re.search(r"\b(?:while|whereas|however|but|limits?|exceeds?|only|violat|conflict|fails?|mismatch|differs?)\b", reason_low))
        )
        reason_looks_compliant = (
            not reason
            or _is_non_breach_action(reason)
            or (_disc_explicitly_compliant(reason_low) and not mixed_balanced_summary)
        )
        if (not mixed_balanced_summary) and (reason_looks_compliant or (raw_status != "NON_COMPLIANT")):
            if quant_conflicts:
                c_sum = "; ".join(dict.fromkeys(quant_conflicts[:2]))[:180]
                structured_res["reason"] = (
                    f"Non-compliant conflict detected: cited internal policy requirement violates or differs from the checked constraint ({c_sum})."
                )
            elif nc_discs:
                structured_res["reason"] = f"Non-compliant conflict detected: {nc_discs[0]}"
            else:
                structured_res["reason"] = "Non-compliant conflict detected between your internal policy and the checked rule."

        overall_act = str(structured_res.get("recommended_action") or "").strip()
        if _is_non_breach_action(overall_act):
            if nc_actions:
                structured_res["recommended_action"] = " ".join(dict.fromkeys(nc_actions[:2]))
            else:
                structured_res["recommended_action"] = "Update the conflicting internal policy requirement so it aligns with the checked rule."

    elif final_status == "INSUFFICIENT_EVIDENCE":
        reason = str(structured_res.get("reason") or "").strip()
        if (not reason) or _is_non_breach_action(reason):
            structured_res["reason"] = "No matching policy clause was found in the indexed documents to verify this requirement."
        for f in findings:
            if isinstance(f, dict) and f.get("clause_status") == "INSUFFICIENT_EVIDENCE" and _is_non_breach_action(f.get("recommended_action")):
                f["recommended_action"] = "Add an internal policy clause addressing this requirement and rebuild the search index."
        if _is_non_breach_action(structured_res.get("recommended_action")):
            structured_res["recommended_action"] = "Add or upload a policy clause addressing this topic, rebuild the policy search index, and re-run the check."

    else:  # COMPLIANT
        reason = str(structured_res.get("reason") or "").strip()
        if raw_status != "COMPLIANT" or (
            _NON_COMPLIANT_DISC_RE.search(reason.lower())
            and not re.search(r"\bno\s+(?:violation|discrepancy|conflict|mismatch|non[-_\s]?compliance)\b", reason.lower())
        ):
            structured_res["reason"] = "All evaluated internal policy clauses satisfy the checked requirements."
        overall_act = str(structured_res.get("recommended_action") or "").strip()
        if (raw_status != "COMPLIANT" and overall_act and not _is_non_breach_action(overall_act)) or (
            _NON_COMPLIANT_DISC_RE.search(overall_act.lower())
            and not re.search(r"\bno\s+(?:violation|discrepancy|conflict|change)\b", overall_act.lower())
        ):
            structured_res["recommended_action"] = "No changes required — existing internal policies satisfy the checked rule."


def classify_finding_status(
    finding: dict,
    fallback_status: Optional[str] = None,
    regulation_text: Optional[str] = None,
) -> str:
    """Classify one finding deterministically into COMPLIANT, NON_COMPLIANT, or INSUFFICIENT_EVIDENCE."""
    if not isinstance(finding, dict):
        return _normalize_verdict_label(fallback_status) or "INSUFFICIENT_EVIDENCE"

    explicit = _normalize_verdict_label(finding.get("clause_status") or finding.get("status"))
    quote = str(finding.get("exact_quotation") or "").strip()
    has_quote = bool(quote and quote.lower() not in ("none", "n/a"))
    disc = str(finding.get("discrepancy") or "")
    disc_low = disc.lower()

    # 1. Objective quantitative breach in cited policy vs regulatory provision cannot be masked as COMPLIANT
    conflict_reg = _find_quantitative_conflict_detail(finding, regulation_text=regulation_text)
    if conflict_reg is not None:
        claimed_compliant = explicit == "COMPLIANT" or (
            explicit != "NON_COMPLIANT"
            and _disc_explicitly_compliant(disc_low)
        )
        if claimed_compliant:
            finding["_quant_override"] = conflict_reg
            if not disc.startswith("[Quantitative Constraint Violation]"):
                q_short = quote[:140] + ("..." if len(quote) > 140 else "")
                r_short = conflict_reg[:140] + ("..." if len(conflict_reg) > 140 else "")
                finding["discrepancy"] = (
                    f"[Quantitative Constraint Violation] Cited policy requirement (\"{q_short}\") "
                    f"conflicts with the regulatory constraint (\"{r_short}\")."
                )
            if _is_non_breach_action(finding.get("recommended_action")):
                finding["recommended_action"] = "Update the internal policy threshold to comply with the regulatory requirement."
        return "NON_COMPLIANT"

    # 1B. Guard against false unit-mismatch rejections on equivalent length clauses (e.g., 'atleast 12 length' vs 'at least 12 characters')
    if _is_false_length_unit_quibble(finding, regulation_text=regulation_text):
        finding["_quibble_override"] = True
        finding["discrepancy"] = "Policy satisfies the checked length requirement (equivalent length units)."
        finding["recommended_action"] = "None"
        return "COMPLIANT"

    # 2. Genuine topic-absence / insufficient-evidence finding with no cited policy quote
    if explicit == "INSUFFICIENT_EVIDENCE":
        return "INSUFFICIENT_EVIDENCE"
    if not has_quote and _INSUFFICIENT_DISC_RE.search(disc_low) and not _NON_COMPLIANT_DISC_RE.search(disc_low):
        return "INSUFFICIENT_EVIDENCE"

    # 3. Explicit per-clause non-compliance (unless discrepancy explicitly states a compliant match & no action needed)
    if explicit == "NON_COMPLIANT":
        if _disc_explicitly_compliant(disc_low) and _is_non_breach_action(finding.get("recommended_action")):
            finding["recommended_action"] = "None"
            return "COMPLIANT"
        return "NON_COMPLIANT"
    if _NON_COMPLIANT_DISC_RE.search(disc_low) and not re.search(r"\bno\s+(?:violation|discrepancy|conflict|mismatch)\b", disc_low):
        return "NON_COMPLIANT"

    # 4. If no explicit clause_status and discrepancy flags missing topic (without overriding a cited NON_COMPLIANT omission)
    fb = _normalize_verdict_label(fallback_status)
    if explicit is None and _INSUFFICIENT_DISC_RE.search(disc_low) and not _disc_explicitly_compliant(disc_low):
        if not has_quote or fb != "NON_COMPLIANT":
            return "INSUFFICIENT_EVIDENCE"

    if explicit == "COMPLIANT":
        return "COMPLIANT"
    if _disc_explicitly_compliant(disc_low):
        return "COMPLIANT"

    return fb or "INSUFFICIENT_EVIDENCE"


def consolidate_compliance_verdict(
    structured_res: dict,
    regulation_text: Optional[str] = None,
) -> dict:
    """Consolidate per-finding verdicts into a conservative, audit-grade overall compliance status.

    Precedence across evaluated findings:
      1. Any NON_COMPLIANT finding -> NON_COMPLIANT (cannot be overridden by compliant findings)
      2. Else any INSUFFICIENT_EVIDENCE finding -> INSUFFICIENT_EVIDENCE
      3. Else if all findings are COMPLIANT -> preserve COMPLIANT (never force COMPLIANT if raw
         reasoning/status explicitly failed and omitted a finding unless consolidated findings override)
    """
    if not isinstance(structured_res, dict):
        return structured_res

    raw_status = _normalize_verdict_label(structured_res.get("status")) or "INSUFFICIENT_EVIDENCE"
    findings = structured_res.get("findings")
    if not isinstance(findings, list):
        findings = []
        structured_res["findings"] = findings

    if not findings:
        _synchronize_verdict_consistency(structured_res, findings, raw_status, raw_status, [], regulation_text=regulation_text)
        structured_res["status"] = raw_status
        structured_res["verdict_consolidation"] = {
            "raw_llm_status": raw_status,
            "consolidated_status": raw_status,
            "finding_counts": {"COMPLIANT": 0, "NON_COMPLIANT": 0, "INSUFFICIENT_EVIDENCE": 0},
            "overridden": False,
        }
        return structured_res

    counts = {"COMPLIANT": 0, "NON_COMPLIANT": 0, "INSUFFICIENT_EVIDENCE": 0}
    quant_conflicts: List[str] = []
    quibble_overridden = False
    for f in findings:
        cls = classify_finding_status(f, fallback_status=raw_status, regulation_text=regulation_text)
        if isinstance(f, dict):
            ov = f.pop("_quant_override", None)
            if ov:
                quant_conflicts.append(str(ov))
            if f.pop("_quibble_override", False):
                quibble_overridden = True
            f["clause_status"] = cls
        counts[cls] = counts.get(cls, 0) + 1

    reason_low = str(structured_res.get("reason") or "").lower()
    reason_has_breach = bool(
        _NON_COMPLIANT_DISC_RE.search(reason_low)
        and not re.search(r"\bno\s+(?:violation|discrepancy|conflict|non[-_\s]?compliance)\b", reason_low)
    )

    if counts["NON_COMPLIANT"] > 0:
        final_status = "NON_COMPLIANT"
    elif counts["INSUFFICIENT_EVIDENCE"] > 0:
        final_status = "INSUFFICIENT_EVIDENCE"
    elif quibble_overridden and counts["COMPLIANT"] == len(findings):
        final_status = "COMPLIANT"
    elif reason_has_breach and counts["COMPLIANT"] > 0:
        final_status = "NON_COMPLIANT"
    else:
        has_explicit_clauses = any(
            isinstance(f, dict) and _normalize_verdict_label(f.get("clause_status")) == "COMPLIANT"
            for f in findings
        )
        final_status = "COMPLIANT" if (has_explicit_clauses and raw_status == "COMPLIANT") else raw_status

    _synchronize_verdict_consistency(
        structured_res,
        findings,
        final_status,
        raw_status,
        quant_conflicts,
        regulation_text=regulation_text,
    )

    structured_res["status"] = final_status
    structured_res["verdict_consolidation"] = {
        "raw_llm_status": raw_status,
        "consolidated_status": final_status,
        "finding_counts": counts,
        "overridden": final_status != raw_status,
    }
    return structured_res


def _normalize_for_match(text: str) -> str:
    """Normalize whitespace and casing for quotation matching."""
    return " ".join(str(text).lower().split())


def _strip_punctuation(text: str) -> str:
    """Normalize punctuation and collapse whitespace for resilient verbatim matching."""
    return " ".join(re.sub(r"[^a-z0-9\s]", " ", str(text).lower()).split())


_CLAIM_FILLER_TOKENS = frozenset({
    "required", "requirement", "requirements", "missing", "lack", "lacks",
    "address", "addresses", "addressed", "internal", "compliant", "compliance",
    "non", "violates", "violation", "exceeds", "mandate", "mandates", "directive",
    "rule", "standard", "clause", "provision", "specific", "mismatch",
    "vendor", "vendors", "supplier", "suppliers", "customer", "customers",
    "user", "users", "data", "system", "systems", "corporate", "organization",
})

_DOMAIN_CONCEPT_GROUPS = (
    frozenset({"day", "days", "month", "months", "year", "years", "retention", "retain", "retained", "archive", "archived", "delete", "deleted", "deletion", "erasure", "purge", "purging"}),
    frozenset({"aes", "128", "256", "encrypt", "encrypted", "encryption", "cipher", "kms", "key", "keys", "hsm", "fips", "rotation", "rotated"}),
    frozenset({"mfa", "factor", "multi", "authentication", "password", "iam", "vpn", "session", "timeout", "credentials"}),
    frozenset({"soc", "iso", "27001", "certification", "certifications", "audit", "audits", "review", "attestation", "questionnaire"}),
    frozenset({"ai", "bias", "fairness", "model", "models", "algorithmic", "training", "train", "opt", "consent", "dpa", "human", "oversight"}),
    frozenset({"breach", "incident", "dpo", "notify", "notification", "hours", "discovery", "authority", "regulatory"}),
    frozenset({"offboarding", "termination", "revoke", "revoked", "revocation"}),
    frozenset({"ransomware", "rto", "recovery", "snapshot", "snapshots", "backup", "backups"}),
)


def _extract_concept_buckets(tokens: set[str]) -> set[int]:
    return {i for i, grp in enumerate(_DOMAIN_CONCEPT_GROUPS) if tokens.intersection(grp)}


def _check_claim_topical_support(quote_text: str, claim_text: str) -> bool:
    """Verify whether cited quotation aligns topically when claim references a concrete compliance domain."""
    q_tokens = _extract_keywords(quote_text) - _CLAIM_FILLER_TOKENS
    c_tokens = _extract_keywords(claim_text) - _CLAIM_FILLER_TOKENS
    c_buckets = _extract_concept_buckets(c_tokens)
    if not c_buckets or not q_tokens:
        return True
    if q_tokens.intersection(c_tokens):
        return True
    return bool(_extract_concept_buckets(q_tokens).intersection(c_buckets))


NEGATION_TOKENS = frozenset({
    "not", "no", "never", "neither", "nor", "without", "unless",
    "except", "prohibit", "prohibited", "prohibits", "forbidden",
    "forbids", "cannot", "cant", "dont", "wont", "doesnt", "isnt",
})


def _extract_numbers(text: str) -> set[str]:
    """Extract numeric and date-like quantities (e.g. '30', '12', '256', '2026')."""
    return set(re.findall(r"\b\d+(?:[./:-]\d+)*\b", str(text)))


def _extract_polarity_tokens(text: str) -> set[str]:
    """Extract negation / prohibition markers that invert legal meaning."""
    words = re.findall(r"[a-z]+", str(text).lower())
    return {w for w in words if w in NEGATION_TOKENS}


def _find_best_matching_sentence(raw_text: str, quote_tokens: set[str]) -> str:
    """Return the sentence inside a policy chunk sharing the most tokens with the cited quotation."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?\n])\s+", raw_text) if s.strip()]
    if not sentences or not quote_tokens:
        return raw_text
    best_sent = sentences[0]
    best_hits = -1
    for sent in sentences:
        hits = len(quote_tokens.intersection(_extract_keywords(sent)))
        if hits > best_hits:
            best_hits = hits
            best_sent = sent
    return best_sent


def verify_finding_evidence(
    findings: List[dict],
    retrieved_nodes: List[Any],
    verdict_status: Optional[str] = None,
) -> List[dict]:
    """Verify every cited finding against retrieved evidence chunks and resolve true source document.

    Verification tiers:
    - VERIFIED: Verbatim or punctuation-normalized substring present in retrieved evidence with topical support.
    - PARTIAL: Opening 35-char anchor or >=72% meaningful token overlap WITH numeric/date parity
      AND negation/polarity parity (or verbatim quote whose topical alignment with the claim is weak).
    - UNVERIFIED: Quotation absent from chunks, contains altered numbers/dates or flipped negations,
      or missing quotation on a non-omission NON_COMPLIANT finding.
    """
    node_records = []
    for node in retrieved_nodes:
        raw_text = node.get_content() if hasattr(node, "get_content") else str(node)
        inner = getattr(node, "node", node)
        meta = getattr(inner, "metadata", {}) or {}
        doc_name = meta.get("file_name")
        node_records.append({
            "raw": raw_text,
            "doc_name": doc_name,
            "page_number": meta.get("page_number"),
            "norm": _normalize_for_match(raw_text),
            "stripped": _strip_punctuation(raw_text),
            "tokens": _extract_keywords(raw_text),
            "numbers": _extract_numbers(raw_text),
        })

    norm_status = str(verdict_status or "").strip().upper()
    omission_markers = ("not mention", "absent", "omit", "omits", "no clause", "lacks", "does not address", "not include", "missing")

    verified_findings: List[dict] = []
    for f in findings:
        f_copy = dict(f)
        quote = f.get("exact_quotation", "") or f.get("conflicting_text", "")
        claimed_doc = f_copy.get("source_document", "Internal Policy Context")
        claim_text = f"{f.get('regulatory_provision', '')} {f.get('discrepancy', '')}"

        if not quote or str(quote).strip().lower() in ("none", "n/a", "no conflict", ""):
            if norm_status == "NON_COMPLIANT":
                disc_low = str(f.get("discrepancy", "")).lower()
                if any(m in disc_low for m in omission_markers):
                    f_copy["is_verified"] = True
                    f_copy["verification_level"] = "PARTIAL"
                    f_copy["attribution_status"] = "omission_claim"
                    f_copy["topical_support"] = True
                    f_copy["verification_note"] = "Policy omission noted without direct conflicting quotation."
                else:
                    f_copy["is_verified"] = False
                    f_copy["verification_level"] = "UNVERIFIED"
                    f_copy["attribution_status"] = "missing_quotation"
                    f_copy["topical_support"] = False
                    f_copy["verification_note"] = "⚠️ UNVERIFIED: No verbatim quotation cited for NON_COMPLIANT breach."
            else:
                f_copy["is_verified"] = True
                f_copy["verification_level"] = "VERIFIED"
                f_copy["attribution_status"] = "not_applicable"
                f_copy["topical_support"] = True
                f_copy["verification_note"] = "No specific violation quotation cited."
            verified_findings.append(f_copy)
            continue

        norm_quote = _normalize_for_match(quote)
        stripped_quote = _strip_punctuation(quote)
        quote_tokens = _extract_keywords(str(quote))
        quote_nums = _extract_numbers(str(quote))
        quote_neg = _extract_polarity_tokens(str(quote))
        sub_probe = norm_quote[:35] if len(norm_quote) >= 35 else norm_quote

        matched_doc: Optional[str] = None
        matched_page: Optional[int] = None
        match_tier = "UNVERIFIED"
        conflict_reason: Optional[str] = None
        best_overlap = 0.0
        best_overlap_record: Optional[dict] = None
        anchor_record: Optional[dict] = None

        for nr in node_records:
            if norm_quote in nr["norm"] or (
                stripped_quote and len(stripped_quote) >= 15 and stripped_quote in nr["stripped"] and quote_nums.issubset(nr["numbers"])
            ):
                match_tier = "VERIFIED"
                matched_doc = nr["doc_name"]
                matched_page = nr.get("page_number")
                break
            if sub_probe and len(sub_probe) >= 15 and sub_probe in nr["norm"]:
                anchor_record = nr

            if quote_tokens and nr["tokens"]:
                overlap = len(quote_tokens.intersection(nr["tokens"])) / len(quote_tokens)
                if overlap > best_overlap:
                    best_overlap = overlap
                    best_overlap_record = nr

        # Validate PARTIAL candidates strictly against numeric/date parity & negation parity
        candidate_nr = None
        if match_tier == "UNVERIFIED":
            if anchor_record is not None:
                candidate_nr = anchor_record
            elif best_overlap >= 0.72 and len(quote_tokens) >= 4 and best_overlap_record is not None:
                candidate_nr = best_overlap_record

            if candidate_nr is not None:
                best_sent = _find_best_matching_sentence(candidate_nr["raw"], quote_tokens)
                sent_neg = _extract_polarity_tokens(best_sent)
                if quote_nums and not quote_nums.issubset(candidate_nr["numbers"]):
                    conflict_reason = "Numeric/date values in quotation do not match retrieved policy evidence."
                elif quote_neg != sent_neg:
                    conflict_reason = "Negation or obligation polarity in quotation conflicts with policy text."
                else:
                    match_tier = "PARTIAL"
                    matched_doc = candidate_nr["doc_name"]
                    matched_page = candidate_nr.get("page_number")

        # Resolve / validate source_document attribution when matched to a specific file
        attribution_status = "unverified"
        topical_ok = True
        if match_tier in ("VERIFIED", "PARTIAL"):
            f_copy["is_verified"] = True
            topical_ok = _check_claim_topical_support(str(quote), claim_text)
            if not topical_ok and match_tier == "VERIFIED":
                match_tier = "PARTIAL"

            if matched_page is not None:
                f_copy["page_number"] = matched_page

            if matched_doc:
                if not claimed_doc or claimed_doc in ("Internal Policy Context", "N/A", "None", "Policy Context"):
                    f_copy["source_document"] = matched_doc
                    attribution_status = "auto_resolved"
                elif matched_doc.lower() == str(claimed_doc).lower():
                    attribution_status = "confirmed"
                else:
                    f_copy["claimed_source_document"] = claimed_doc
                    f_copy["source_document"] = matched_doc
                    attribution_status = "corrected"
            else:
                attribution_status = "confirmed"

            loc_detail = (
                f"{matched_doc}, Page {matched_page}"
                if (matched_doc and matched_page is not None)
                else (matched_doc or (f"Page {matched_page}" if matched_page is not None else ""))
            )
            if not topical_ok:
                f_copy["verification_note"] = (
                    f"⚠ Verbatim match in {loc_detail or 'policy context'}, but weak topical relevance to cited provision."
                )
            else:
                note = "Verified verbatim in retrieved policy context" if match_tier == "VERIFIED" else "Partially verified in retrieved policy context"
                f_copy["verification_note"] = f"{note} ({loc_detail})." if loc_detail else f"{note}."
        else:
            f_copy["is_verified"] = False
            topical_ok = False
            if conflict_reason:
                f_copy["verification_note"] = f"⚠️ UNVERIFIED: {conflict_reason}"
            else:
                f_copy["verification_note"] = "⚠️ UNVERIFIED: Cited phrasing was not found in retrieved policy evidence chunks."

        f_copy["verification_level"] = match_tier
        f_copy["attribution_status"] = attribution_status
        f_copy["topical_support"] = topical_ok
        verified_findings.append(f_copy)

    return verified_findings


def summarize_evidence_quality(verified_findings: List[dict]) -> Dict[str, Any]:
    """Compute summary verification metrics across all findings in an audit."""
    total = len(verified_findings)
    if total == 0:
        return {
            "total_findings": 0,
            "verified_count": 0,
            "partial_count": 0,
            "unverified_count": 0,
            "evidence_confidence_pct": 100.0,
        }

    verified_c = sum(1 for f in verified_findings if f.get("verification_level") == "VERIFIED")
    partial_c = sum(1 for f in verified_findings if f.get("verification_level") == "PARTIAL")
    unverified_c = sum(1 for f in verified_findings if not f.get("is_verified", False))
    effective_verified = verified_c + (0.75 * partial_c)
    confidence_pct = round((effective_verified / total) * 100.0, 1)

    return {
        "total_findings": total,
        "verified_count": verified_c,
        "partial_count": partial_c,
        "unverified_count": unverified_c,
        "evidence_confidence_pct": confidence_pct,
    }


# --- Unified Compliance Audit Engine ---

def build_ollama_llm(model_name: str, base_url: str) -> Ollama:
    """Create a deterministic, low-latency Ollama LLM instance."""
    ok, err_msg = validate_ollama_url(base_url)
    if not ok:
        raise ValueError(err_msg)
    return Ollama(
        model=model_name,
        base_url=base_url,
        request_timeout=120.0,
        context_window=DEFAULT_CONTEXT_WINDOW,
        keep_alive=OLLAMA_KEEP_ALIVE,
        json_mode=True,
        thinking=False,
        additional_kwargs={
            "num_ctx": DEFAULT_CONTEXT_WINDOW,
            "temperature": 0.0,
            "num_predict": OLLAMA_MAX_TOKENS,
            "top_k": 20,
            "top_p": 0.9,
        },
    )


class ComplianceAuditEngine:
    """Unified execution engine shared by Single Audit, Multi-PDF Audit, Batch Suite, and Drift Monitor."""

    @staticmethod
    def run_single_audit(
        regulation_text: str,
        regulation_title: Optional[str],
        index: VectorStoreIndex,
        llm: Ollama,
        total_indexed_points: int,
        selected_llm: str,
        selected_embed: str,
        active_embed_dim: Optional[int],
        save_to_db: bool = True,
        db_path: Optional[str] = None,
        similarity_top_k: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Execute one full-corpus hybrid retrieval, deterministic LLM check, and evidence verification."""
        if not regulation_text or not regulation_text.strip():
            raise ValueError("Regulation text cannot be empty.")

        t_total_start = time.perf_counter()

        # 1. Intelligent Full-Corpus Retrieval & Hybrid Ranking
        t_ret_start = time.perf_counter()
        retrieved_nodes, retrieval_stats = PolicyRetrievalEngine.retrieve_and_rank(
            index=index,
            query_text=regulation_text,
            total_points=total_indexed_points,
            top_k_override=similarity_top_k,
        )
        ctx_win = getattr(llm, "context_window", None)
        reserve_tokens = OLLAMA_MAX_TOKENS + 600
        dynamic_budget = (
            max(DEFAULT_CONTEXT_MAX_CHARS, int(max(ctx_win - reserve_tokens, 2000) * 4.0))
            if isinstance(ctx_win, int) and ctx_win > 0
            else DEFAULT_CONTEXT_MAX_CHARS
        )
        attributed_context, chunks_sent, was_truncated = PolicyRetrievalEngine.format_attributed_context_with_stats(
            retrieved_nodes, max_chars=dynamic_budget
        )
        retrieval_stats["chunks_sent_to_llm"] = chunks_sent
        retrieval_stats["context_truncated"] = was_truncated
        retrieval_stats["prompt_coverage_pct"] = (
            round((chunks_sent / max(total_indexed_points, len(retrieved_nodes), 1)) * 100, 1)
            if retrieved_nodes
            else 0.0
        )
        t_retrieval = time.perf_counter() - t_ret_start

        # 2. Deterministic Local LLM Compliance Reasoning
        t_llm_start = time.perf_counter()
        prompt_str = format_compliance_prompt(
            context_str=attributed_context,
            query_str=regulation_text,
        )
        llm_resp = llm.complete(prompt_str)
        raw_text = getattr(llm_resp, "text", str(llm_resp))
        raw_meta = getattr(llm_resp, "raw", None)
        done_reason = raw_meta.get("done_reason") if isinstance(raw_meta, dict) else None
        t_llm = time.perf_counter() - t_llm_start

        # 3. JSON Parse + Algorithmic Evidence & Source Verification
        t_parse_start = time.perf_counter()
        structured_res = clean_and_parse_json(raw_text, regulation_text=regulation_text)
        if done_reason == "length" and "raw_output" in structured_res:
            structured_res["reason"] = (
                f"{structured_res.get('reason', '')} (Output reached token limit {OLLAMA_MAX_TOKENS}; increase max tokens if complex.)"
            ).strip()
        retrieval_stats["done_reason"] = done_reason
        retrieval_stats["output_truncated"] = done_reason == "length"
        verified_findings = verify_finding_evidence(
            structured_res.get("findings", []),
            retrieved_nodes,
            verdict_status=structured_res.get("status"),
        )
        evidence_summary = summarize_evidence_quality(verified_findings)
        t_parse = time.perf_counter() - t_parse_start

        t_total = time.perf_counter() - t_total_start
        status = structured_res.get("status", "INSUFFICIENT_EVIDENCE")

        # 4. Persistence to Audit DB
        saved_id = None
        if save_to_db:
            saved_id = audit_db.save_audit_record(
                regulation_text=regulation_text,
                status=status,
                reason=structured_res.get("reason", ""),
                findings=verified_findings,
                recommended_action=structured_res.get("recommended_action", ""),
                regulation_title=regulation_title,
                model_used=selected_llm,
                embedding_model=selected_embed,
                vector_dim=active_embed_dim,
                chunks_retrieved=len(retrieved_nodes),
                execution_time_seconds=t_total,
                db_path=db_path,
            )

        return {
            "audit_id": saved_id,
            "regulation_title": regulation_title or regulation_text.strip().split("\n")[0][:80],
            "regulation_text": regulation_text,
            "status": status,
            "structured_res": structured_res,
            "verified_findings": verified_findings,
            "evidence_summary": evidence_summary,
            "retrieved_nodes": retrieved_nodes,
            "retrieval_stats": retrieval_stats,
            "raw_response": raw_text,
            "timings": {
                "retrieval_s": round(t_retrieval, 3),
                "llm_s": round(t_llm, 3),
                "verify_s": round(t_parse, 4),
                "total_s": round(t_total, 3),
            },
        }

    @staticmethod
    def run_batch_audit(
        items: List[Dict[str, str]],
        index: VectorStoreIndex,
        llm: Ollama,
        total_indexed_points: int,
        selected_llm: str,
        selected_embed: str,
        active_embed_dim: Optional[int],
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
        save_to_db: bool = True,
        db_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Evaluate multiple clauses, PDFs, or regulatory benchmarks uniformly."""
        if not items:
            raise ValueError("No regulatory items provided for batch audit.")

        batch_start = time.perf_counter()
        results: List[Dict[str, Any]] = []
        audit_ids: List[int] = []

        for idx, item in enumerate(items):
            if progress_callback:
                progress_callback(idx + 1, len(items), item.get("title", f"Item #{idx + 1}"))

            res = ComplianceAuditEngine.run_single_audit(
                regulation_text=item["text"],
                regulation_title=item.get("title"),
                index=index,
                llm=llm,
                total_indexed_points=total_indexed_points,
                selected_llm=selected_llm,
                selected_embed=selected_embed,
                active_embed_dim=active_embed_dim,
                save_to_db=save_to_db,
                db_path=db_path,
            )
            results.append(res)
            if res.get("audit_id") is not None:
                audit_ids.append(res["audit_id"])

        total_count = len(results)
        compliant_c = sum(1 for r in results if r["status"] == "COMPLIANT")
        non_compliant_c = sum(1 for r in results if r["status"] == "NON_COMPLIANT")
        insufficient_c = sum(1 for r in results if r["status"] == "INSUFFICIENT_EVIDENCE")
        batch_score = round((compliant_c / total_count) * 100, 1) if total_count > 0 else 0.0

        all_findings = [f for r in results for f in r.get("verified_findings", [])]
        overall_evidence = summarize_evidence_quality(all_findings)

        return {
            "results": results,
            "audit_ids": audit_ids,
            "total_count": total_count,
            "compliant_count": compliant_c,
            "non_compliant_count": non_compliant_c,
            "insufficient_count": insufficient_c,
            "batch_score_pct": batch_score,
            "evidence_summary": overall_evidence,
            "total_latency_s": round(time.perf_counter() - batch_start, 2),
        }
