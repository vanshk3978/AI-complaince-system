"""Enterprise GRC Design System, Custom HTML/SVG Visualizations & Real Analytics.

Palette:
- Near-black navy canvas: #0B0F19
- Sidebar: #101827
- Main panels: #151E2E
- Elevated cards: #1B2638
- Subtle slate borders: #29364A
- Primary accent: #4F83E8 | Muted cyan: #35BFCB
- Primary text: #E8EEF7 | Secondary text: #94A3B8
- Semantic: Success #10B981 | Warning #F59E0B | Critical #EF4444
"""

import html
from typing import Any, Dict, List

import altair as alt
import pandas as pd
import streamlit as st


# --- Enterprise Dark Palette ---
PALETTE = {
    "bg_main": "#0B0F19",
    "bg_sidebar": "#101827",
    "bg_panel": "#151E2E",
    "bg_elevated": "#1B2638",
    "border": "#29364A",
    "border_soft": "rgba(41, 54, 74, 0.75)",
    "primary": "#4F83E8",
    "cyan": "#35BFCB",
    "success": "#10B981",
    "warning": "#F59E0B",
    "critical": "#EF4444",
    "text_primary": "#E8EEF7",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
}


# --- Crisp Lucide-Style Inline SVG Icons ---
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
    "download": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/>',
    "info": '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>',
}


def lucide_svg(name: str, color: str = "#94A3B8", size: int = 15) -> str:
    """Return a clean inline Lucide SVG icon string."""
    inner = _LUCIDE_PATHS.get(name, _LUCIDE_PATHS["shield"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.8" '
        f'stroke-linecap="round" stroke-linejoin="round" style="vertical-align:middle; flex-shrink:0;">'
        f"{inner}</svg>"
    )


def inject_midnight_theme():
    """Inject restrained near-black navy GRC SaaS design tokens and component styles."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        :root {
            --grc-bg: #0B0F19;
            --grc-sidebar: #101827;
            --grc-panel: #151E2E;
            --grc-elevated: #1B2638;
            --grc-border: #29364A;
            --grc-primary: #4F83E8;
            --grc-cyan: #35BFCB;
            --grc-success: #10B981;
            --grc-warning: #F59E0B;
            --grc-critical: #EF4444;
            --grc-text: #E8EEF7;
            --grc-muted: #94A3B8;
            --grc-dim: #64748B;
        }

        html, body, [data-testid="stAppViewContainer"], .stApp {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
            background-color: var(--grc-bg) !important;
            color: var(--grc-text) !important;
            -webkit-font-smoothing: antialiased;
        }

        [data-testid="stHeader"] {
            background-color: rgba(11, 15, 25, 0.9) !important;
            border-bottom: 1px solid var(--grc-border);
        }

        /* Tight, structured canvas container positioned cleanly below Streamlit top bar */
        .block-container {
            padding-top: 2.75rem !important;
            padding-bottom: 2rem !important;
            padding-left: 1.75rem !important;
            padding-right: 1.75rem !important;
            max-width: 1380px !important;
        }

        /* Compact Enterprise Sidebar */
        [data-testid="stSidebar"] {
            background-color: var(--grc-sidebar) !important;
            border-right: 1px solid var(--grc-border) !important;
        }
        [data-testid="stSidebar"] .block-container {
            padding-top: 0.85rem !important;
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
        }

        .grc-brand-wrap {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 4px 2px 10px 2px;
            border-bottom: 1px solid var(--grc-border);
            margin-bottom: 10px;
        }
        .grc-brand-left {
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .grc-brand-icon {
            width: 26px;
            height: 26px;
            border-radius: 6px;
            background: var(--grc-elevated);
            border: 1px solid var(--grc-border);
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .grc-brand-name {
            font-size: 11.5px;
            font-weight: 700;
            letter-spacing: 0.05em;
            color: var(--grc-text);
            margin: 0;
            line-height: 1.2;
        }
        .grc-brand-sub {
            font-size: 10px;
            color: var(--grc-muted);
            margin: 1px 0 0 0;
            line-height: 1.2;
        }
        .grc-ver-chip {
            font-size: 9.5px;
            font-weight: 600;
            color: var(--grc-muted);
            background: var(--grc-panel);
            border: 1px solid var(--grc-border);
            border-radius: 4px;
            padding: 1px 5px;
        }
        .grc-nav-section {
            font-size: 9.5px;
            font-weight: 600;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: var(--grc-dim);
            margin: 2px 0 4px 6px;
        }

        /* Sleek Sidebar Radio Navigation */
        [data-testid="stSidebar"] div[role="radiogroup"] {
            gap: 1px !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label {
            background: transparent !important;
            border: none !important;
            border-left: 2px solid transparent !important;
            border-radius: 6px !important;
            padding: 6px 9px !important;
            margin: 0 !important;
            cursor: pointer !important;
            transition: background-color 0.12s ease !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background: rgba(27, 38, 56, 0.75) !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label[data-checked="true"],
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background: rgba(79, 131, 232, 0.12) !important;
            border-left: 2px solid #4F83E8 !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
            display: none !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label p {
            font-size: 12.5px !important;
            font-weight: 500 !important;
            color: var(--grc-muted) !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:hover p {
            color: var(--grc-text) !important;
        }
        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) p {
            color: #E8EEF7 !important;
            font-weight: 600 !important;
        }

        .grc-conn-box {
            background: var(--grc-bg);
            border: 1px solid var(--grc-border);
            border-radius: 7px;
            padding: 8px 10px;
            margin-top: 8px;
        }
        .grc-conn-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 11px;
            color: var(--grc-muted);
            padding: 2px 0;
        }

        /* Compact Workspace Headers */
        .grc-page-hdr {
            padding: 2px 0 12px 0;
            border-bottom: 1px solid var(--grc-border);
            margin-bottom: 16px;
        }
        .grc-kicker {
            display: inline-flex;
            align-items: center;
            gap: 5px;
            font-size: 10px;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: var(--grc-cyan);
            margin-bottom: 3px;
        }
        .grc-title {
            font-size: 20px !important;
            font-weight: 600 !important;
            letter-spacing: -0.02em;
            color: var(--grc-text);
            margin: 0;
            line-height: 1.25;
        }
        .grc-subtitle {
            font-size: 12.5px;
            color: var(--grc-muted);
            margin: 3px 0 0 0;
        }
        .grc-ts-pill {
            display: inline-block;
            font-size: 11px;
            color: var(--grc-muted);
            background: var(--grc-panel);
            border: 1px solid var(--grc-border);
            border-radius: 5px;
            padding: 2px 8px;
            margin-left: 8px;
            vertical-align: middle;
        }

        /* Custom 4-Column Enterprise KPI Grid (Equal Height Guaranteed) */
        .grc-kpi-grid {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 14px;
            margin-bottom: 16px;
        }
        @media (max-width: 980px) {
            .grc-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        .grc-kpi-card {
            background: var(--grc-panel);
            border: 1px solid var(--grc-border);
            border-radius: 10px;
            padding: 14px 16px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            min-height: 108px;
        }
        .grc-kpi-head {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 8px;
        }
        .grc-kpi-lbl {
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--grc-muted);
        }
        .grc-kpi-icon-badge {
            width: 26px;
            height: 26px;
            border-radius: 6px;
            background: var(--grc-elevated);
            border: 1px solid var(--grc-border);
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .grc-kpi-val {
            font-size: 26px;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            letter-spacing: -0.02em;
            color: var(--grc-text);
            margin: 6px 0 4px 0;
            line-height: 1.1;
        }
        .grc-kpi-foot {
            display: flex;
            align-items: center;
            gap: 6px;
            font-size: 11.5px;
            color: var(--grc-muted);
        }
        .grc-dot {
            width: 6px;
            height: 6px;
            border-radius: 50%;
            display: inline-block;
            flex-shrink: 0;
        }

        /* Custom Compliance Health Panel */
        .grc-card-title {
            font-size: 13px;
            font-weight: 600;
            color: var(--grc-text);
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 12px;
        }
        .grc-card-title-left {
            display: inline-flex;
            align-items: center;
            gap: 7px;
        }
        .grc-health-top {
            display: flex;
            align-items: center;
            gap: 18px;
            padding-bottom: 14px;
            border-bottom: 1px solid var(--grc-border);
        }
        .grc-seg-bar {
            display: flex;
            height: 7px;
            width: 100%;
            background: var(--grc-elevated);
            border-radius: 999px;
            overflow: hidden;
            margin: 12px 0 12px 0;
        }
        .grc-ev-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-size: 12px;
            padding: 6px 0;
            border-bottom: 1px solid rgba(41, 54, 74, 0.55);
        }
        .grc-ev-row:last-child { border-bottom: none; }
        .grc-ev-left {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            color: var(--grc-muted);
        }
        .grc-ev-right {
            font-variant-numeric: tabular-nums;
            font-weight: 600;
            color: var(--grc-text);
        }
        .grc-ev-sub {
            font-weight: 400;
            color: var(--grc-dim);
            font-size: 11px;
            margin-left: 4px;
        }

        /* Custom Enterprise HTML Audit Table */
        .grc-table-wrap {
            width: 100%;
            overflow-x: auto;
            border: 1px solid var(--grc-border);
            border-radius: 8px;
            background: #101827;
        }
        .grc-table {
            width: 100%;
            border-collapse: collapse;
            font-size: 12.5px;
        }
        .grc-table th {
            text-align: left;
            padding: 9px 12px;
            font-size: 10.5px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: var(--grc-muted);
            background: var(--grc-elevated);
            border-bottom: 1px solid var(--grc-border);
            white-space: nowrap;
        }
        .grc-table td {
            padding: 9px 12px;
            color: var(--grc-text);
            border-bottom: 1px solid rgba(41, 54, 74, 0.6);
            vertical-align: middle;
        }
        .grc-table tr:last-child td { border-bottom: none; }
        .grc-table tbody tr:hover { background: rgba(27, 38, 56, 0.65); }

        /* Semantic Badges */
        .mi-pill {
            display: inline-flex;
            align-items: center;
            gap: 4px;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 10px;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            white-space: nowrap;
        }
        .mi-pill-ok { background: rgba(16, 185, 129, 0.12); color: #10B981; border: 1px solid rgba(16, 185, 129, 0.3); }
        .mi-pill-fail { background: rgba(239, 68, 68, 0.12); color: #EF4444; border: 1px solid rgba(239, 68, 68, 0.3); }
        .mi-pill-warn { background: rgba(245, 158, 11, 0.12); color: #F59E0B; border: 1px solid rgba(245, 158, 11, 0.3); }
        .mi-pill-info { background: rgba(79, 131, 232, 0.12); color: #6E9DF0; border: 1px solid rgba(79, 131, 232, 0.32); }
        .mi-pill-cyan { background: rgba(53, 191, 203, 0.10); color: #35BFCB; border: 1px solid rgba(53, 191, 203, 0.28); }

        /* Reusable Surface & Widget Chrome Overrides */
        .mi-section-title {
            font-size: 13px;
            font-weight: 600;
            color: var(--grc-text);
            margin: 0 0 10px 0;
            display: flex;
            align-items: center;
            gap: 7px;
        }
        .mi-step-badge {
            display: inline-block;
            font-size: 10px;
            font-weight: 600;
            letter-spacing: 0.08em;
            color: #4F83E8;
            background: rgba(79, 131, 232, 0.10);
            border: 1px solid rgba(79, 131, 232, 0.28);
            border-radius: 5px;
            padding: 2px 7px;
            margin-bottom: 8px;
        }
        .mi-callout {
            background: var(--grc-sidebar);
            border: 1px solid var(--grc-border);
            border-left: 3px solid #4F83E8;
            border-radius: 8px;
            padding: 9px 13px;
            font-size: 12px;
            color: var(--grc-muted);
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            gap: 8px;
        }
        .mi-meta-grid {
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 10px;
            background: var(--grc-sidebar);
            border: 1px solid var(--grc-border);
            border-radius: 8px;
            padding: 10px 12px;
            margin: 10px 0 12px 0;
        }
        .mi-meta-item-lbl {
            font-size: 10px;
            font-weight: 600;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            color: var(--grc-dim);
        }
        .mi-meta-item-val {
            font-size: 12.5px;
            font-weight: 500;
            color: var(--grc-text);
            margin-top: 2px;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: var(--grc-panel) !important;
            border: 1px solid var(--grc-border) !important;
            border-radius: 10px !important;
        }

        [data-testid="stMetric"] {
            background-color: var(--grc-sidebar) !important;
            border: 1px solid var(--grc-border) !important;
            border-radius: 8px !important;
            padding: 9px 12px !important;
        }
        [data-testid="stMetricLabel"] p {
            font-size: 10.5px !important;
            font-weight: 600 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.04em !important;
            color: var(--grc-muted) !important;
        }
        [data-testid="stMetricValue"] {
            font-size: 19px !important;
            font-weight: 700 !important;
            font-variant-numeric: tabular-nums !important;
            color: var(--grc-text) !important;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 4px;
            border-bottom: 1px solid var(--grc-border);
            margin-bottom: 14px;
        }
        .stTabs [data-baseweb="tab"] {
            background: transparent !important;
            border: none !important;
            border-bottom: 2px solid transparent !important;
            padding: 7px 13px !important;
            font-size: 12.5px !important;
            font-weight: 500 !important;
            color: var(--grc-muted) !important;
        }
        .stTabs [aria-selected="true"] {
            color: var(--grc-text) !important;
            font-weight: 600 !important;
            border-bottom: 2px solid #4F83E8 !important;
        }

        textarea, input {
            background-color: var(--grc-bg) !important;
            border: 1px solid var(--grc-border) !important;
            color: var(--grc-text) !important;
            border-radius: 7px !important;
            font-size: 13px !important;
        }
        textarea:focus, input:focus {
            border-color: #4F83E8 !important;
            box-shadow: 0 0 0 1px #4F83E8 !important;
        }
        [data-baseweb="select"] > div {
            background-color: var(--grc-bg) !important;
            border: 1px solid var(--grc-border) !important;
            border-radius: 7px !important;
            color: var(--grc-text) !important;
            font-size: 12.5px !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: var(--grc-sidebar) !important;
            border: 1px dashed var(--grc-border) !important;
            border-radius: 8px !important;
        }
        [data-testid="stExpander"] {
            background-color: var(--grc-panel) !important;
            border: 1px solid var(--grc-border) !important;
            border-radius: 8px !important;
        }

        div.stButton > button, div.stDownloadButton > button {
            border-radius: 7px !important;
            font-weight: 600 !important;
            font-size: 12.5px !important;
            padding: 0.44rem 0.85rem !important;
            transition: background-color 0.12s ease, border-color 0.12s ease !important;
        }
        div.stButton > button[kind="primary"],
        div.stDownloadButton > button[kind="primary"] {
            background-color: #4F83E8 !important;
            border: 1px solid #4F83E8 !important;
            color: #FFFFFF !important;
        }
        div.stButton > button[kind="primary"]:hover,
        div.stDownloadButton > button[kind="primary"]:hover {
            background-color: #3E72D6 !important;
            border-color: #3E72D6 !important;
        }
        div.stButton > button[kind="secondary"],
        div.stDownloadButton > button[kind="secondary"],
        div.stDownloadButton > button:not([kind="primary"]) {
            background-color: var(--grc-elevated) !important;
            border: 1px solid var(--grc-border) !important;
            color: var(--grc-text) !important;
        }
        div.stButton > button[kind="secondary"]:hover,
        div.stDownloadButton > button[kind="secondary"]:hover,
        div.stDownloadButton > button:not([kind="primary"]):hover {
            background-color: #223047 !important;
            border-color: #4F83E8 !important;
        }

        .mi-divider {
            border: none;
            border-top: 1px solid var(--grc-border);
            margin: 10px 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def compact_html(raw_html: str) -> str:
    """Strip leading indentation per line so Streamlit Markdown never parses HTML as <pre><code>."""
    return "\n".join(line.lstrip() for line in raw_html.splitlines() if line.strip())


def render_html(raw_html: str):
    """Render compact HTML cleanly without Streamlit Markdown indentation bugs."""
    st.markdown(compact_html(raw_html), unsafe_allow_html=True)


def render_page_header(kicker: str, title: str, subtitle: str, icon_name: str = "shield", badge_text: str = ""):
    """Render compact, restrained GRC workspace header."""
    badge_html = f'<span class="grc-ts-pill">{html.escape(badge_text)}</span>' if badge_text else ""
    render_html(
        f"""
        <div class="grc-page-hdr">
            <div class="grc-kicker">
                {lucide_svg(icon_name, color="#35BFCB", size=13)}
                <span>{html.escape(kicker)}</span>
            </div>
            <div class="grc-title">{html.escape(title)}{badge_html}</div>
            <p class="grc-subtitle">{html.escape(subtitle)}</p>
        </div>
        """
    )


def render_callout_notice(text: str, accent: str = "#4F83E8", icon_name: str = "info"):
    """Render a compact restrained governance notice bar."""
    render_html(
        f"""
        <div class="mi-callout" style="border-left-color: {accent};">
            {lucide_svg(icon_name, color=accent, size=15)}
            <span>{html.escape(text)}</span>
        </div>
        """
    )


def render_kpi_strip(cards: List[Dict[str, Any]]):
    """Render 4 equal-height KPI cards inside a single CSS grid for uniform enterprise alignment."""
    items_html = []
    for c in cards:
        items_html.append(
            f'<div class="grc-kpi-card">'
            f'<div class="grc-kpi-head">'
            f'<span class="grc-kpi-lbl">{html.escape(str(c["label"]))}</span>'
            f'<span class="grc-kpi-icon-badge">{lucide_svg(c["icon"], color=c["accent"], size=14)}</span>'
            f'</div>'
            f'<div class="grc-kpi-val">{html.escape(str(c["value"]))}</div>'
            f'<div class="grc-kpi-foot">'
            f'<span class="grc-dot" style="background:{c["accent"]};"></span>'
            f'<span>{html.escape(str(c["desc"]))}</span>'
            f'</div>'
            f'</div>'
        )
    render_html(f'<div class="grc-kpi-grid">{"".join(items_html)}</div>')


def render_kpi_card(symbol_title: str, value: Any, description: str, accent_color: str, icon_name: str):
    """Single KPI card helper preserved for compatibility."""
    render_kpi_strip([{"label": symbol_title, "value": value, "desc": description, "accent": accent_color, "icon": icon_name}])


def render_compliance_health_widget(health_stats: Dict[str, Any], analytics: Dict[str, Any]):
    """Render compact circular SVG health ring + segmented evidence breakdown inside one card."""
    score = float(health_stats.get("health_score_pct", 0.0))
    rating_lbl = str(health_stats.get("rating_label", "UNTESTED"))
    rating_col = str(health_stats.get("rating_color", "#94A3B8"))

    radius = 42
    circ = 2 * 3.14159265 * radius
    clamped = max(0.0, min(100.0, score))
    dash_filled = (clamped / 100.0) * circ
    dash_empty = circ - dash_filled

    ver_pct = analytics["verified_pct"]
    part_pct = analytics["partial_pct"]
    unver_pct = analytics["unverified_pct"]

    evaluated = analytics["compliant_audits"] + analytics["non_compliant_audits"]
    insufficient = analytics["insufficient_audits"]

    render_html(
        f"""
        <div>
            <div class="grc-card-title">
                <span class="grc-card-title-left">
                    {lucide_svg("shield", "#35BFCB", 15)}
                    <span>Compliance Health &amp; Evidence Integrity</span>
                </span>
                <span style="font-size:11px; color:#94A3B8; font-weight:500;">{analytics['total_findings_analysed']} findings</span>
            </div>
            <div class="grc-health-top">
                <svg width="100" height="100" viewBox="0 0 104 104" style="flex-shrink:0;">
                    <circle cx="52" cy="52" r="{radius}" fill="none" stroke="#1B2638" stroke-width="9" />
                    <circle cx="52" cy="52" r="{radius}" fill="none" stroke="{rating_col}" stroke-width="9"
                        stroke-linecap="round"
                        stroke-dasharray="{dash_filled:.2f} {dash_empty:.2f}"
                        transform="rotate(-90 52 52)" />
                    <text x="52" y="50" text-anchor="middle" fill="#E8EEF7" font-size="18" font-weight="700" font-family="Inter, sans-serif">{score}%</text>
                    <text x="52" y="64" text-anchor="middle" fill="#64748B" font-size="8.5" font-weight="600" letter-spacing="0.06em" font-family="Inter, sans-serif">HEALTH</text>
                </svg>
                <div style="min-width:0;">
                    <div style="font-size:11px; font-weight:700; color:{rating_col}; letter-spacing:0.05em; text-transform:uppercase;">
                        {html.escape(rating_lbl)}
                    </div>
                    <div style="font-size:12px; color:#94A3B8; margin-top:4px; line-height:1.45;">
                        Evaluated audits: <strong style="color:#E8EEF7;">{evaluated}</strong><br/>
                        Inconclusive: <strong style="color:#E8EEF7;">{insufficient}</strong>
                    </div>
                </div>
            </div>
            <div class="grc-seg-bar" title="Evidence Distribution">
                <div style="width:{ver_pct}%; background:#10B981;"></div>
                <div style="width:{part_pct}%; background:#F59E0B;"></div>
                <div style="width:{unver_pct}%; background:#EF4444;"></div>
            </div>
            <div>
                <div class="grc-ev-row">
                    <span class="grc-ev-left"><span class="grc-dot" style="background:#10B981;"></span>Verified Evidence</span>
                    <span class="grc-ev-right">{ver_pct}% <span class="grc-ev-sub">({analytics['verified_count']})</span></span>
                </div>
                <div class="grc-ev-row">
                    <span class="grc-ev-left"><span class="grc-dot" style="background:#F59E0B;"></span>Partial Evidence</span>
                    <span class="grc-ev-right">{part_pct}% <span class="grc-ev-sub">({analytics['partial_count']})</span></span>
                </div>
                <div class="grc-ev-row">
                    <span class="grc-ev-left"><span class="grc-dot" style="background:#EF4444;"></span>Unverified Evidence</span>
                    <span class="grc-ev-right">{unver_pct}% <span class="grc-ev-sub">({analytics['unverified_count']})</span></span>
                </div>
            </div>
        </div>
        """
    )


def render_audit_activity_table(records: List[Dict[str, Any]], max_rows: int = 8):
    """Render styled HTML enterprise GRC table for recent audit activity."""
    rows_html = []
    for r in records[:max_rows]:
        status = str(r.get("status", "INSUFFICIENT_EVIDENCE")).upper()
        risk = classify_record_risk(r)

        if status == "COMPLIANT":
            st_badge = '<span class="mi-pill mi-pill-ok">✓ Compliant</span>'
        elif status == "NON_COMPLIANT":
            st_badge = '<span class="mi-pill mi-pill-fail">✕ Non-Compliant</span>'
        else:
            st_badge = '<span class="mi-pill mi-pill-warn">⚠ Insufficient</span>'

        if risk == "CRITICAL":
            rk_badge = '<span class="mi-pill mi-pill-fail">Critical</span>'
        elif risk == "HIGH":
            rk_badge = '<span class="mi-pill mi-pill-warn">High</span>'
        elif risk == "MEDIUM":
            rk_badge = '<span class="mi-pill mi-pill-info">Medium</span>'
        else:
            rk_badge = '<span class="mi-pill mi-pill-ok">Low</span>'

        doc_title = html.escape((r.get("regulation_title") or "Compliance Check")[:68])
        ts_val = html.escape(str(r.get("timestamp", "")))
        rows_html.append(
            f'<tr>'
            f'<td style="font-weight:600; color:#94A3B8; font-variant-numeric:tabular-nums;">#{r["id"]}</td>'
            f'<td style="font-weight:500; color:#E8EEF7;">{doc_title}</td>'
            f'<td style="color:#94A3B8; font-variant-numeric:tabular-nums; white-space:nowrap;">{ts_val}</td>'
            f'<td>{st_badge}</td>'
            f'<td>{rk_badge}</td>'
            f'</tr>'
        )

    render_html(
        f"""
        <div class="grc-table-wrap">
            <table class="grc-table">
                <thead>
                    <tr>
                        <th style="width:70px;">Audit ID</th>
                        <th>Document / Regulation</th>
                        <th style="width:155px;">Date</th>
                        <th style="width:135px;">Status</th>
                        <th style="width:105px;">Risk</th>
                    </tr>
                </thead>
                <tbody>
                    {"".join(rows_html)}
                </tbody>
            </table>
        </div>
        """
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


# --- Coordinated Muted Enterprise Altair Charts ---

def build_risk_distribution_chart(risk_counts: Dict[str, int], height: int = 242) -> alt.Chart:
    """Coordinated muted risk distribution bar chart with zero excess decoration."""
    df = pd.DataFrame([
        {"Risk": "Critical", "Count": risk_counts.get("CRITICAL", 0), "Order": 1},
        {"Risk": "High", "Count": risk_counts.get("HIGH", 0), "Order": 2},
        {"Risk": "Medium", "Count": risk_counts.get("MEDIUM", 0), "Order": 3},
        {"Risk": "Low", "Count": risk_counts.get("LOW", 0), "Order": 4},
    ])
    color_scale = alt.Scale(
        domain=["Critical", "High", "Medium", "Low"],
        range=["#D9534F", "#E09F3E", "#4F83E8", "#2E9F75"],
    )
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=3, height=18)
        .encode(
            x=alt.X(
                "Count:Q",
                title="Audits",
                axis=alt.Axis(
                    tickMinStep=1,
                    format="d",
                    gridColor="#212E42",
                    domainColor="#29364A",
                    tickColor="#29364A",
                    labelColor="#94A3B8",
                    titleColor="#64748B",
                    titleFontSize=10.5,
                ),
            ),
            y=alt.Y(
                "Risk:N",
                sort=alt.SortField("Order"),
                title=None,
                axis=alt.Axis(
                    domain=False,
                    tickSize=0,
                    labelColor="#CBD5E1",
                    labelFontSize=11.5,
                    labelOverlap=False,
                    labelPadding=6,
                ),
            ),
            color=alt.Color(
                "Risk:N",
                scale=color_scale,
                legend=alt.Legend(
                    title=None,
                    labelColor="#94A3B8",
                    labelFontSize=10.5,
                    orient="bottom",
                    direction="horizontal",
                    columns=4,
                    symbolType="circle",
                    symbolSize=55,
                ),
            ),
            tooltip=["Risk", "Count"],
        )
        .properties(height=height)
        .configure_view(strokeWidth=0, fill="#151E2E")
        .configure(background="#151E2E", padding={"left": 4, "right": 8, "top": 6, "bottom": 4})
    )


def build_trend_chart(trend_rows: List[Dict[str, Any]], height: int = 242) -> alt.Chart:
    """Coordinated chronological compliance posture chart across persisted DB audits."""
    label_map = {
        "COMPLIANT": "Compliant",
        "INSUFFICIENT_EVIDENCE": "Insufficient",
        "NON_COMPLIANT": "Non-Compliant",
    }
    mapped_rows = [
        {**row, "Verdict": label_map.get(str(row.get("Status", "")).upper(), "Insufficient")}
        for row in trend_rows
    ]
    df = pd.DataFrame(mapped_rows)
    status_scale = alt.Scale(
        domain=["Compliant", "Insufficient", "Non-Compliant"],
        range=["#2E9F75", "#E09F3E", "#D9534F"],
    )
    base = alt.Chart(df).encode(
        x=alt.X(
            "Audit ID:N",
            sort=alt.SortField("id_num"),
            title="Audit Run",
            axis=alt.Axis(
                domainColor="#29364A",
                tickColor="#29364A",
                labelColor="#94A3B8",
                titleColor="#64748B",
                titleFontSize=10.5,
                labelAngle=0,
            ),
        ),
        y=alt.Y(
            "Score Value:Q",
            scale=alt.Scale(domain=[-5, 110]),
            title="Posture Score",
            axis=alt.Axis(
                values=[0, 50, 100],
                gridColor="#212E42",
                domain=False,
                tickSize=0,
                labelColor="#94A3B8",
                titleColor="#64748B",
                titleFontSize=10.5,
            ),
        ),
    )
    area = base.mark_area(color="#4F83E8", opacity=0.09)
    line = base.mark_line(color="#4F83E8", strokeWidth=1.8)
    points = base.mark_circle(size=68, opacity=0.95).encode(
        color=alt.Color(
            "Verdict:N",
            scale=status_scale,
            legend=alt.Legend(
                title=None,
                labelColor="#94A3B8",
                labelFontSize=10.5,
                orient="bottom",
                direction="horizontal",
                columns=3,
                symbolType="circle",
                symbolSize=55,
            ),
        ),
        tooltip=["Audit ID", "Timestamp", "Verdict", "Risk"],
    )
    return (
        (area + line + points)
        .properties(height=height)
        .configure_view(strokeWidth=0, fill="#151E2E")
        .configure(background="#151E2E", padding={"left": 4, "right": 8, "top": 6, "bottom": 4})
    )


def build_evidence_quality_chart(analytics: Dict[str, Any], height: int = 195) -> alt.Chart:
    """Clean Evidence Verification breakdown chart."""
    df = pd.DataFrame([
        {"Tier": "Verified", "Count": analytics["verified_count"], "Percent": analytics["verified_pct"]},
        {"Tier": "Partial", "Count": analytics["partial_count"], "Percent": analytics["partial_pct"]},
        {"Tier": "Unverified", "Count": analytics["unverified_count"], "Percent": analytics["unverified_pct"]},
    ])
    scale = alt.Scale(domain=["Verified", "Partial", "Unverified"], range=["#2E9F75", "#E09F3E", "#D9534F"])
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3, width=32)
        .encode(
            x=alt.X("Tier:N", title=None, axis=alt.Axis(domainColor="#29364A", tickSize=0, labelColor="#CBD5E1", labelAngle=0)),
            y=alt.Y("Count:Q", title="Citations", axis=alt.Axis(tickMinStep=1, gridColor="#212E42", domain=False, tickSize=0, labelColor="#94A3B8", titleColor="#64748B")),
            color=alt.Color("Tier:N", scale=scale, legend=None),
            tooltip=["Tier", "Count", "Percent"],
        )
        .properties(height=height)
        .configure_view(strokeWidth=0, fill="#151E2E")
        .configure(background="#151E2E")
    )
