"""Midnight Intelligence Enterprise Design System, Lucide Icons & Real Analytics Helpers.

Provides consistent dark-slate SaaS styling, SVG Lucide icons, Altair dark-theme charts,
and deterministic analytics aggregation derived strictly from SQLite audit records.
"""

import html
from typing import Any, Dict, List

import altair as alt
import pandas as pd
import streamlit as st

import audit_db


# --- Midnight Intelligence Palette ---
PALETTE = {
    "bg_main": "#0B1120",
    "bg_sidebar": "#111827",
    "bg_card": "#151F32",
    "bg_card_elevated": "#1B2840",
    "border_subtle": "rgba(148, 163, 184, 0.16)",
    "border_strong": "rgba(59, 130, 246, 0.35)",
    "primary": "#3B82F6",
    "cyan": "#22D3EE",
    "success": "#10B981",
    "warning": "#F59E0B",
    "critical": "#EF4444",
    "text_primary": "#F1F5F9",
    "text_secondary": "#CBD5E1",
    "text_muted": "#94A3B8",
}


# --- Lucide-Style Inline SVG Icon System ---
_LUCIDE_PATHS = {
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "x": '<circle cx="12" cy="12" r="10"/><line x1="15" y1="9" x2="9" y2="15"/><line x1="9" y1="9" x2="15" y2="15"/>',
    "alert": '<path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "risk": '<polygon points="12 2 22 8.5 22 15.5 12 22 2 15.5 2 8.5 12 2"/><line x1="12" y1="8" x2="12" y2="13"/><line x1="12" y1="16" x2="12.01" y2="16"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "docs": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/>',
    "analytics": '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/>',
    "drift": '<polyline points="16 3 21 3 21 8"/><line x1="4" y1="20" x2="21" y2="3"/><polyline points="21 16 21 21 16 21"/><line x1="15" y1="15" x2="21" y2="21"/><line x1="4" y1="4" x2="9" y2="9"/>',
    "report": '<rect x="3" y="3" width="18" height="18" rx="2" ry="2"/><line x1="7" y1="8" x2="17" y2="8"/><line x1="7" y1="12" x2="17" y2="12"/><line x1="7" y1="16" x2="13" y2="16"/>',
    "settings": '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 0 1 0 2.83 2 2 0 0 1-2.83 0l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 0 1-2.83 0 2 2 0 0 1 0-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 0 1 0-2.83 2 2 0 0 1 2.83 0l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 0 1 2.83 0 2 2 0 0 1 0 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>',
    "grid": '<rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/>',
}


def lucide_svg(name: str, color: str = "#3B82F6", size: int = 18) -> str:
    """Return an inline crisp Lucide SVG icon string."""
    inner = _LUCIDE_PATHS.get(name, _LUCIDE_PATHS["shield"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.9" '
        f'stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle; flex-shrink:0;">'
        f"{inner}</svg>"
    )


def inject_midnight_theme():
    """Inject the Midnight Intelligence enterprise CSS design system into Streamlit."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --mi-bg: #0B1120;
            --mi-sidebar: #111827;
            --mi-card: #151F32;
            --mi-card-hover: #19253B;
            --mi-border: rgba(148, 163, 184, 0.16);
            --mi-primary: #3B82F6;
            --mi-cyan: #22D3EE;
            --mi-success: #10B981;
            --mi-warning: #F59E0B;
            --mi-critical: #EF4444;
            --mi-text: #F1F5F9;
            --mi-text-sec: #CBD5E1;
            --mi-muted: #94A3B8;
        }

        html, body, [data-testid="stAppViewContainer"], .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
            background-color: var(--mi-bg) !important;
            color: var(--mi-text) !important;
        }

        [data-testid="stHeader"] {
            background-color: rgba(11, 17, 32, 0.85) !important;
            border-bottom: 1px solid var(--mi-border);
        }

        /* Main block spacing */
        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1380px !important;
        }

        /* Sidebar Midnight Intelligence Navigation */
        [data-testid="stSidebar"] {
            background-color: var(--mi-sidebar) !important;
            border-right: 1px solid var(--mi-border) !important;
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 1.1rem !important;
        }

        /* Transform sidebar nav radio into crisp vertical enterprise navigation items */
        [data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 4px !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label {
            background: transparent !important;
            border: 1px solid transparent !important;
            border-radius: 8px !important;
            padding: 8px 12px !important;
            margin: 0 !important;
            cursor: pointer !important;
            transition: background-color 0.15s ease, border-color 0.15s ease !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background: rgba(59, 130, 246, 0.08) !important;
            border-color: rgba(59, 130, 246, 0.18) !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: rgba(59, 130, 246, 0.14) !important;
            border-color: rgba(59, 130, 246, 0.4) !important;
            border-left: 3px solid #3B82F6 !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
            display: none !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label p {
            font-size: 13.5px !important;
            font-weight: 500 !important;
            color: var(--mi-text-sec) !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
            color: #FFFFFF !important;
            font-weight: 600 !important;
        }

        /* Brand Header & Page Title System */
        .mi-brand-box {
            background: #0F172A;
            border: 1px solid var(--mi-border);
            border-radius: 10px;
            padding: 12px 13px;
            margin-bottom: 12px;
        }
        .mi-brand-title {
            font-size: 12.5px;
            font-weight: 800;
            letter-spacing: 0.06em;
            color: #F8FAFC;
            margin: 0;
            line-height: 1.25;
        }
        .mi-brand-sub {
            font-size: 11px;
            color: #94A3B8;
            margin: 2px 0 0 0;
        }
        .mi-version-pill {
            display: inline-block;
            margin-top: 7px;
            padding: 2px 8px;
            font-size: 10px;
            font-weight: 600;
            color: #22D3EE;
            background: rgba(34, 211, 238, 0.1);
            border: 1px solid rgba(34, 211, 238, 0.25);
            border-radius: 999px;
        }

        .mi-page-header {
            padding: 16px 20px;
            background: var(--mi-card);
            border: 1px solid var(--mi-border);
            border-radius: 12px;
            margin-bottom: 18px;
            box-shadow: 0 4px 20px rgba(0, 0, 0, 0.25);
        }
        .mi-page-kicker {
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #22D3EE;
            margin-bottom: 4px;
        }
        .mi-page-title {
            font-size: 24px;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #F8FAFC;
            margin: 0;
        }
        .mi-page-sub {
            font-size: 13.5px;
            color: var(--mi-muted);
            margin: 4px 0 0 0;
        }

        /* Enterprise KPI Cards */
        .mi-kpi-card {
            background: var(--mi-card);
            border: 1px solid var(--mi-border);
            border-radius: 12px;
            padding: 16px 18px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.2);
            height: 100%;
        }
        .mi-kpi-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 10px;
        }
        .mi-kpi-label {
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.03em;
            color: var(--mi-muted);
            text-transform: uppercase;
        }
        .mi-kpi-value {
            font-size: 30px;
            font-weight: 700;
            letter-spacing: -0.03em;
            color: #F8FAFC;
            line-height: 1.1;
            margin-bottom: 6px;
        }
        .mi-kpi-desc {
            font-size: 12px;
            color: var(--mi-muted);
        }
        .mi-kpi-bar {
            height: 3px;
            border-radius: 2px;
            margin-top: 10px;
            opacity: 0.85;
        }

        /* Generic Structured Card */
        .mi-card {
            background: var(--mi-card);
            border: 1px solid var(--mi-border);
            border-radius: 12px;
            padding: 18px 20px;
            margin-bottom: 16px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.18);
        }
        .mi-section-title {
            font-size: 14px;
            font-weight: 600;
            color: #F8FAFC;
            letter-spacing: 0.01em;
            margin: 0 0 10px 0;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .mi-step-badge {
            display: inline-block;
            font-size: 10.5px;
            font-weight: 700;
            letter-spacing: 0.08em;
            color: #3B82F6;
            background: rgba(59, 130, 246, 0.12);
            border: 1px solid rgba(59, 130, 246, 0.3);
            border-radius: 6px;
            padding: 2px 8px;
            margin-bottom: 6px;
        }

        /* Status & Risk Badges */
        .mi-pill {
            display: inline-block;
            padding: 3px 9px;
            border-radius: 999px;
            font-size: 11px;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        .mi-pill-ok { background: rgba(16, 185, 129, 0.14); color: #10B981; border: 1px solid rgba(16, 185, 129, 0.35); }
        .mi-pill-fail { background: rgba(239, 68, 68, 0.14); color: #EF4444; border: 1px solid rgba(239, 68, 68, 0.35); }
        .mi-pill-warn { background: rgba(245, 158, 11, 0.14); color: #F59E0B; border: 1px solid rgba(245, 158, 11, 0.35); }
        .mi-pill-info { background: rgba(59, 130, 246, 0.14); color: #3B82F6; border: 1px solid rgba(59, 130, 246, 0.35); }
        .mi-pill-cyan { background: rgba(34, 211, 238, 0.12); color: #22D3EE; border: 1px solid rgba(34, 211, 238, 0.32); }

        /* Clean Buttons & Inputs */
        div.stButton > button, div.stDownloadButton > button {
            border-radius: 8px !important;
            font-weight: 600 !important;
            font-size: 13.5px !important;
            padding: 0.5rem 1rem !important;
            border: 1px solid var(--mi-border) !important;
            transition: background-color 0.15s ease, border-color 0.15s ease !important;
        }
        div.stButton > button[kind="primary"] {
            background-color: #3B82F6 !important;
            border-color: #3B82F6 !important;
            color: #FFFFFF !important;
        }
        div.stButton > button[kind="primary"]:hover {
            background-color: #2563EB !important;
            border-color: #2563EB !important;
        }
        div.stButton > button[kind="secondary"], div.stDownloadButton > button {
            background-color: #1B2840 !important;
            color: #E2E8F0 !important;
        }
        div.stButton > button[kind="secondary"]:hover, div.stDownloadButton > button:hover {
            border-color: #3B82F6 !important;
            color: #FFFFFF !important;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--mi-card) !important;
            border-color: var(--mi-border) !important;
            border-radius: 12px !important;
        }

        textarea, input, select {
            background-color: #0F172A !important;
            border-color: rgba(148, 163, 184, 0.22) !important;
            color: #F1F5F9 !important;
            border-radius: 8px !important;
            font-size: 13.5px !important;
        }
        textarea:focus, input:focus {
            border-color: #3B82F6 !important;
            box-shadow: 0 0 0 1px #3B82F6 !important;
        }

        .mi-sidebar-status {
            font-size: 11.5px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 4px 0;
            color: var(--mi-text-sec);
        }
        .mi-divider {
            border: none;
            border-top: 1px solid var(--mi-border);
            margin: 14px 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(kicker: str, title: str, subtitle: str):
    """Render standardized Midnight Intelligence header banner."""
    st.markdown(
        f"""
        <div class="mi-page-header">
            <div class="mi-page-kicker">{html.escape(kicker)}</div>
            <h1 class="mi-page-title">{html.escape(title)}</h1>
            <p class="mi-page-sub">{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(symbol_title: str, value: Any, description: str, accent_color: str, icon_name: str):
    """Render a crisp enterprise KPI card with icon and accent indicator."""
    st.markdown(
        f"""
        <div class="mi-kpi-card">
            <div class="mi-kpi-top">
                <span class="mi-kpi-label">{html.escape(symbol_title)}</span>
                {lucide_svg(icon_name, color=accent_color, size=18)}
            </div>
            <div class="mi-kpi-value">{html.escape(str(value))}</div>
            <div class="mi-kpi-desc">{html.escape(description)}</div>
            <div class="mi-kpi-bar" style="background:{accent_color};"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --- Real Database Analytics Aggregator (Zero Fabricated Data) ---

def classify_record_risk(record: Dict[str, Any]) -> str:
    """Deterministically derive risk level (CRITICAL, HIGH, MEDIUM, LOW) from real audit record data."""
    status = str(record.get("status", "")).upper()
    findings = record.get("findings") or []
    title_reason = f"{record.get('regulation_title', '')} {record.get('reason', '')}".lower()

    if status == "NON_COMPLIANT":
        has_unverified = any(not f.get("is_verified", True) for f in findings)
        critical_terms = ("privacy", "erasure", "30 day", "30-day", "critical", "breach", "unencrypted", "civil penalt")
        if len(findings) >= 2 or has_unverified or any(k in title_reason for k in critical_terms):
            return "CRITICAL"
        return "HIGH"
    if status == "INSUFFICIENT_EVIDENCE":
        return "MEDIUM"
    return "LOW"


def compute_dashboard_analytics(records: List[Dict[str, Any]], health_stats: Dict[str, Any]) -> Dict[str, Any]:
    """Derive exact real-data metrics for Overview & Intelligence Dashboard strictly from SQLite records."""
    total_audits = len(records)
    compliant_findings = 0
    non_compliant_findings = 0
    high_risk_findings = 0

    verified_count = 0
    partial_count = 0
    unverified_count = 0

    risk_counts = {"CRITICAL": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
    trend_rows = []
    activity_rows = []

    for r in records:
        status = str(r.get("status", "INSUFFICIENT_EVIDENCE")).upper()
        risk_lvl = classify_record_risk(r)
        risk_counts[risk_lvl] = risk_counts.get(risk_lvl, 0) + 1

        findings = r.get("findings") or []
        if findings:
            for f in findings:
                lvl = f.get("verification_level")
                if lvl == "VERIFIED":
                    verified_count += 1
                elif lvl == "PARTIAL":
                    partial_count += 1
                elif lvl == "UNVERIFIED" or not f.get("is_verified", True):
                    unverified_count += 1
                else:
                    verified_count += 1

                if status == "COMPLIANT":
                    compliant_findings += 1
                elif status == "NON_COMPLIANT":
                    non_compliant_findings += 1
                    if risk_lvl in ("CRITICAL", "HIGH"):
                        high_risk_findings += 1
        else:
            if status == "COMPLIANT":
                compliant_findings += 1
            elif status == "NON_COMPLIANT":
                non_compliant_findings += 1
                high_risk_findings += 1

        trend_rows.append({
            "Audit ID": f"#{r['id']}",
            "id_num": int(r["id"]),
            "Timestamp": r.get("timestamp", ""),
            "Status": status,
            "Risk": risk_lvl,
            "Score Value": 100 if status == "COMPLIANT" else (50 if status == "INSUFFICIENT_EVIDENCE" else 0),
        })

        activity_rows.append({
            "Audit ID": r["id"],
            "Document / Regulation": (r.get("regulation_title") or "Regulatory Check")[:70],
            "Date": r.get("timestamp", ""),
            "Status": status,
            "Risk Level": risk_lvl,
        })

    total_findings = verified_count + partial_count + unverified_count
    if total_findings > 0:
        ver_pct = round((verified_count / total_findings) * 100, 1)
        part_pct = round((partial_count / total_findings) * 100, 1)
        unver_pct = round((unverified_count / total_findings) * 100, 1)
    else:
        ver_pct, part_pct, unver_pct = 0.0, 0.0, 0.0

    # Chronological order (oldest -> newest) for trend chart
    trend_rows_chrono = list(reversed(trend_rows[:25]))

    return {
        "total_audits": health_stats.get("total_audits", total_audits),
        "compliant_audits": health_stats.get("compliant_count", 0),
        "non_compliant_audits": health_stats.get("non_compliant_count", 0),
        "insufficient_audits": health_stats.get("insufficient_count", 0),
        "compliant_findings": compliant_findings,
        "non_compliant_findings": non_compliant_findings,
        "high_risk_findings": high_risk_findings,
        "total_findings_analysed": total_findings,
        "verified_pct": ver_pct,
        "partial_pct": part_pct,
        "unverified_pct": unver_pct,
        "verified_count": verified_count,
        "partial_count": partial_count,
        "unverified_count": unverified_count,
        "risk_counts": risk_counts,
        "trend_rows": trend_rows_chrono,
        "activity_rows": activity_rows,
    }


# --- Midnight Intelligence Altair Charts ---

def build_risk_distribution_chart(risk_counts: Dict[str, int]) -> alt.Chart:
    """Build clean Midnight Intelligence horizontal bar chart for risk distribution."""
    df = pd.DataFrame([
        {"Risk Level": "Critical", "Count": risk_counts.get("CRITICAL", 0), "Order": 1},
        {"Risk Level": "High", "Count": risk_counts.get("HIGH", 0), "Order": 2},
        {"Risk Level": "Medium", "Count": risk_counts.get("MEDIUM", 0), "Order": 3},
        {"Risk Level": "Low", "Count": risk_counts.get("LOW", 0), "Order": 4},
    ])
    color_scale = alt.Scale(
        domain=["Critical", "High", "Medium", "Low"],
        range=["#EF4444", "#F59E0B", "#3B82F6", "#10B981"],
    )
    chart = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=5, height=22)
        .encode(
            x=alt.X("Count:Q", title="Audit Count", axis=alt.Axis(tickMinStep=1, gridColor="#1E293B", labelColor="#94A3B8", titleColor="#94A3B8")),
            y=alt.Y("Risk Level:N", sort=alt.SortField("Order"), title=None, axis=alt.Axis(labelColor="#E2E8F0", labelFontSize=12)),
            color=alt.Color("Risk Level:N", scale=color_scale, legend=alt.Legend(title="Severity", labelColor="#CBD5E1", titleColor="#94A3B8", orient="bottom")),
            tooltip=["Risk Level", "Count"],
        )
        .properties(height=185)
        .configure_view(strokeWidth=0, fill="#151F32")
        .configure(background="#151F32")
    )
    return chart


def build_trend_chart(trend_rows: List[Dict[str, Any]]) -> alt.Chart:
    """Build chronological audit posture trend chart from persisted DB entries."""
    df = pd.DataFrame(trend_rows)
    status_scale = alt.Scale(
        domain=["COMPLIANT", "INSUFFICIENT_EVIDENCE", "NON_COMPLIANT"],
        range=["#10B981", "#F59E0B", "#EF4444"],
    )
    base = alt.Chart(df).encode(
        x=alt.X("Audit ID:N", sort=alt.SortField("id_num"), title="Audit Sequence", axis=alt.Axis(labelColor="#94A3B8", titleColor="#94A3B8")),
        y=alt.Y("Score Value:Q", scale=alt.Scale(domain=[0, 110]), title="Compliance Index", axis=alt.Axis(gridColor="#1E293B", labelColor="#94A3B8", titleColor="#94A3B8")),
    )
    line = base.mark_line(color="#3B82F6", strokeWidth=2.2)
    points = base.mark_circle(size=85, opacity=0.95).encode(
        color=alt.Color("Status:N", scale=status_scale, legend=alt.Legend(title="Verdict", labelColor="#CBD5E1", titleColor="#94A3B8", orient="bottom")),
        tooltip=["Audit ID", "Timestamp", "Status", "Risk"],
    )
    return (
        (line + points)
        .properties(height=185)
        .configure_view(strokeWidth=0, fill="#151F32")
        .configure(background="#151F32")
    )


def build_evidence_quality_chart(analytics: Dict[str, Any]) -> alt.Chart:
    """Build clean Evidence Verification quality chart."""
    df = pd.DataFrame([
        {"Tier": "Verified", "Count": analytics["verified_count"], "Percent": analytics["verified_pct"]},
        {"Tier": "Partial", "Count": analytics["partial_count"], "Percent": analytics["partial_pct"]},
        {"Tier": "Unverified", "Count": analytics["unverified_count"], "Percent": analytics["unverified_pct"]},
    ])
    scale = alt.Scale(domain=["Verified", "Partial", "Unverified"], range=["#10B981", "#F59E0B", "#EF4444"])
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, width=38)
        .encode(
            x=alt.X("Tier:N", title=None, axis=alt.Axis(labelColor="#E2E8F0", labelAngle=0)),
            y=alt.Y("Count:Q", title="Citations", axis=alt.Axis(tickMinStep=1, gridColor="#1E293B", labelColor="#94A3B8", titleColor="#94A3B8")),
            color=alt.Color("Tier:N", scale=scale, legend=None),
            tooltip=["Tier", "Count", "Percent"],
        )
        .properties(height=190)
        .configure_view(strokeWidth=0, fill="#151F32")
        .configure(background="#151F32")
    )
