"""Generate a comprehensive PDF report documenting all engineering work completed
for the AI Compliance & Policy Drift Monitor project.
"""

from pathlib import Path
from datetime import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    HRFlowable,
    ListFlowable,
    ListItem,
    PageBreak,
    KeepTogether,
)

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PDF = BASE_DIR / "docs" / "final" / "AI_Compliance_Monitor_Complete_Work_Report.pdf"


def make_bullets(items, body_style):
    return ListFlowable(
        [ListItem(Paragraph(item, body_style), bulletColor=colors.HexColor("#1E3A8A")) for item in items],
        bulletType="bullet",
        start="circle",
        leftIndent=16,
        spaceBefore=2,
        spaceAfter=6,
    )


def add_header_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#6B7280"))
    canvas.drawString(
        0.65 * inch,
        0.45 * inch,
        "AI Compliance & Policy Drift Monitor | Complete Engineering & Project Status Report (MDC-AI-301)",
    )
    canvas.drawRightString(
        letter[0] - 0.65 * inch,
        0.45 * inch,
        f"Page {doc.page}",
    )
    canvas.restoreState()


def build_report():
    OUTPUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUTPUT_PDF),
        pagesize=letter,
        rightMargin=0.65 * inch,
        leftMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
        title="AI Compliance & Policy Drift Monitor - Complete Work Report",
        author="Vansh & Suchitra",
    )

    base = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=colors.HexColor("#0F172A"),
            alignment=0,
            spaceAfter=4,
        ),
        "Subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=colors.HexColor("#1D4ED8"),
            spaceAfter=8,
        ),
        "Meta": ParagraphStyle(
            "Meta",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            textColor=colors.HexColor("#475569"),
            spaceAfter=3,
        ),
        "H1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            textColor=colors.HexColor("#1E3A8A"),
            spaceBefore=12,
            spaceAfter=6,
        ),
        "H2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=13.5,
            textColor=colors.HexColor("#0F766E"),
            spaceBefore=8,
            spaceAfter=4,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.3,
            leading=13,
            textColor=colors.HexColor("#1E293B"),
            spaceAfter=5,
        ),
        "Cell": ParagraphStyle(
            "Cell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.3,
            leading=10.8,
            textColor=colors.HexColor("#1E293B"),
        ),
        "CellBold": ParagraphStyle(
            "CellBold",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.3,
            leading=10.8,
            textColor=colors.HexColor("#0F172A"),
        ),
        "HeaderCell": ParagraphStyle(
            "HeaderCell",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.5,
            leading=10.8,
            textColor=colors.white,
        ),
        "Callout": ParagraphStyle(
            "Callout",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.0,
            leading=12.5,
            textColor=colors.HexColor("#0F172A"),
        ),
    }

    story = []

    # ------------------------------------------------------------------
    # HEADER BANNER
    # ------------------------------------------------------------------
    story.append(Paragraph("AI Compliance &amp; Policy Drift Monitor", styles["Title"]))
    story.append(Paragraph("Complete Engineering Summary &amp; Deliverable Report", styles["Subtitle"]))
    story.append(
        Paragraph(
            f"<b>Course:</b> MDC-AI-301 2025 (3rd Semester, CSE AI&amp;ML) &nbsp;|&nbsp; "
            f"<b>Supervisor:</b> Sidharth &nbsp;|&nbsp; "
            f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')}",
            styles["Meta"],
        )
    )
    story.append(
        Paragraph(
            "<b>Team:</b> Vansh (2025a6r057) &amp; Suchitra (2025a6r052) &nbsp;|&nbsp; "
            "<b>Git HEAD:</b> <font name='Courier'>6c59cb7</font> (Working Tree Clean)",
            styles["Meta"],
        )
    )
    story.append(HRFlowable(width="100%", thickness=1.5, color=colors.HexColor("#1E3A8A"), spaceBefore=6, spaceAfter=10))

    # Summary Box
    summary_box = Table(
        [
            [
                Paragraph(
                    "<b>Project Status: 100% Complete Across All Phases</b><br/>"
                    "The platform is a 100% offline, privacy-preserving legal and regulatory compliance intelligence "
                    "system built on <b>Streamlit</b>, <b>LlamaIndex Core</b>, <b>Ollama (qwen3:1.7b)</b>, "
                    "<b>HuggingFace Embeddings (BAAI/bge-small-en-v1.5, 384-dim)</b>, embedded <b>Qdrant Vector DB</b>, "
                    "<b>SQLite (audit_history.db)</b>, and <b>ReportLab</b>. Zero cloud APIs are used.",
                    styles["Callout"],
                )
            ]
        ],
        colWidths=[7.2 * inch],
    )
    summary_box.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#EFF6FF")),
                ("BOX", (0, 0), (-1, -1), 1, colors.HexColor("#93C5FD")),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.extend([summary_box, Spacer(1, 10)])

    # ------------------------------------------------------------------
    # SECTION 1: SYSTEM ARCHITECTURE
    # ------------------------------------------------------------------
    story.append(Paragraph("1. End-to-End Local Architecture", styles["H1"]))
    story.append(
        Paragraph(
            "All document ingestion, vectorization, semantic search, LLM inference, hallucination verification, "
            "SQLite logging, and PDF generation run strictly on the local machine:",
            styles["Body"],
        )
    )
    story.append(
        make_bullets(
            [
                "<b>Document Ingestion &amp; Chunking:</b> Reads internal company policies (<font name='Courier'>.txt</font>, <font name='Courier'>.md</font>, <font name='Courier'>.pdf</font>) from <font name='Courier'>policies/</font> via LlamaIndex <font name='Courier'>SimpleDirectoryReader</font> and splits them using 512-token chunks with 64-token overlap (<font name='Courier'>SentenceSplitter</font>).",
                "<b>Local Vector Storage:</b> Embeds chunks locally using <font name='Courier'>BAAI/bge-small-en-v1.5</font> (384-dimensional dense vectors) and persists them inside <font name='Courier'>./qdrant_db/</font> (collection: <font name='Courier'>policies</font>). Includes vector dimension and embedding compatibility checks (<font name='Courier'>check_index_compatibility</font>).",
                "<b>Full-Corpus Search (No Top-K Limit):</b> Removed the Top-K retrieval slider (<font name='Courier'>853cf1f</font>); <font name='Courier'>get_compliance_query_engine</font> dynamically sets <font name='Courier'>similarity_top_k = max(points_count, 100)</font> so 100% of indexed policy chunks are evaluated every audit.",
                "<b>Deterministic Local LLM Inference:</b> Runs via local Ollama (<font name='Courier'>qwen3:1.7b</font> default) with <font name='Courier'>temperature=0.0</font>, <font name='Courier'>json_mode=True</font>, <font name='Courier'>thinking=False</font>, <font name='Courier'>context_window=2048</font>, <font name='Courier'>num_predict=450</font>, and <font name='Courier'>keep_alive='30m'</font>.",
                "<b>Anti-Hallucination Citation Verification:</b> <font name='Courier'>clean_and_parse_json</font> extracts structured JSON verdicts (<font name='Courier'>COMPLIANT</font>, <font name='Courier'>NON_COMPLIANT</font>, <font name='Courier'>INSUFFICIENT_EVIDENCE</font>), and <font name='Courier'>verify_finding_evidence</font> cross-checks every cited <font name='Courier'>exact_quotation</font> against retrieved source chunks.",
            ],
            styles["Body"],
        )
    )

    # ------------------------------------------------------------------
    # SECTION 2: CHRONOLOGICAL WORK COMPLETED (PHASES 1 - 4)
    # ------------------------------------------------------------------
    story.append(Paragraph("2. Complete Engineering Changelog (Chronological)", styles["H1"]))

    changelog_data = [
        [
            Paragraph("Phase / Commit", styles["HeaderCell"]),
            Paragraph("Key Feature / Engineering Work", styles["HeaderCell"]),
            Paragraph("Implementation Details", styles["HeaderCell"]),
        ],
        [
            Paragraph("<b>Phase 1</b><br/><font name='Courier'>d7c478d / b0bba6c</font>", styles["Cell"]),
            Paragraph("<b>Offline AI Pipeline &amp; Desktop Launcher</b>", styles["CellBold"]),
            Paragraph(
                "Replaced cloud API dependencies with 100% offline Ollama + HuggingFace + Qdrant stack. "
                "Added standalone desktop window launcher (<font name='Courier'>desktop_app.py</font> via <font name='Courier'>pywebview</font>/Edge/Chrome) and <font name='Courier'>start_app.bat</font> that auto-starts Ollama and enforces <font name='Courier'>HF_HUB_OFFLINE=1</font>.",
                styles["Cell"],
            ),
        ],
        [
            Paragraph("<b>Phase 2</b><br/><font name='Courier'>44161f4</font>", styles["Cell"]),
            Paragraph("<b>Audit History Tracker, Health Score &amp; Drift Monitor</b>", styles["CellBold"]),
            Paragraph(
                "Built <font name='Courier'>audit_db.py</font> with SQLite persistence (<font name='Courier'>audit_history.db</font>), Windows-safe <font name='Courier'>@contextmanager</font> connection handling, and status/timestamp indexes. Added Multi-Tab UI: Tab 2 (Audit History with filter/search/delete), Tab 3 (Health Score %, High-Risk Policy Matrix, 10-audit trajectory), and Tab 4 (Proactive Policy Drift Monitor).",
                styles["Cell"],
            ),
        ],
        [
            Paragraph("<b>Enhancement</b><br/><font name='Courier'>853cf1f</font>", styles["Cell"]),
            Paragraph("<b>Full-Corpus Search (Top-K Removal)</b>", styles["CellBold"]),
            Paragraph(
                "Removed the Top-K retrieval limit slider from the UI and configured the LlamaIndex query engine to inspect every indexed point in the Qdrant collection so no policy clause is skipped.",
                styles["Cell"],
            ),
        ],
        [
            Paragraph("<b>Phase 3</b><br/><font name='Courier'>920a0af</font>", styles["Cell"]),
            Paragraph("<b>PDF Exporters, Batch Suites, Policy Manager &amp; Docs</b>", styles["CellBold"]),
            Paragraph(
                "Implemented ReportLab PDF generation (<font name='Courier'>export_audits_pdf</font> &amp; <font name='Courier'>export_single_audit_pdf</font>), CSV/JSON export, Batch Regulatory Clause Suite evaluator (<font name='Courier'>render_batch_audit_view</font>), Sidebar Policy Documents Manager (preview &amp; delete), and complete <font name='Courier'>VIVA_DEMO_GUIDE.md</font>.",
                styles["Cell"],
            ),
        ],
        [
            Paragraph("<b>Scale</b><br/><font name='Courier'>8093c29</font>", styles["Cell"]),
            Paragraph("<b>2 GB File Upload &amp; Streaming Writes</b>", styles["CellBold"]),
            Paragraph(
                "Increased upload limit to 2048 MB (2 GB) in <font name='Courier'>.streamlit/config.toml</font> and <font name='Courier'>desktop_app.py</font> (<font name='Courier'>maxUploadSize</font> &amp; <font name='Courier'>maxMessageSize</font>). Rewrote upload saving to stream 8 MB chunks to disk and added <font name='Courier'>format_file_size</font> (KB/MB/GB).",
                styles["Cell"],
            ),
        ],
        [
            Paragraph("<b>Multi-PDF</b><br/><font name='Courier'>0753f40</font>", styles["Cell"]),
            Paragraph("<b>Direct Regulatory PDF/TXT Audits &amp; Multi-PDF Compare</b>", styles["CellBold"]),
            Paragraph(
                "Added <font name='Courier'>extract_text_from_file</font> using <font name='Courier'>pypdf</font> and multi-encoding text fallback. Users can upload 1 or 2+ PDFs/TXT/MD regulations directly in Tab 1 (Audit Individual PDF or Merge &amp; Audit All) and run Multi-PDF Batch Audits.",
                styles["Cell"],
            ),
        ],
        [
            Paragraph("<b>QA</b><br/><font name='Courier'>6c59cb7</font>", styles["Cell"]),
            Paragraph("<b>Automated Unit Test Resilience</b>", styles["CellBold"]),
            Paragraph(
                "Added unit tests for PDF/TXT extraction and made live Ollama tests in <font name='Courier'>tests/test_pipeline.py</font> gracefully skip when the local Ollama service is stopped, keeping CI/offline verification clean.",
                styles["Cell"],
            ),
        ],
    ]

    changelog_table = Table(changelog_data, colWidths=[1.15 * inch, 2.05 * inch, 4.0 * inch], repeatRows=1)
    changelog_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([changelog_table, Spacer(1, 10)])

    # ------------------------------------------------------------------
    # SECTION 3: USER INTERFACE & FEATURE CAPABILITIES
    # ------------------------------------------------------------------
    story.append(Paragraph("3. Application Features by Workspace Section", styles["H1"]))

    story.append(Paragraph("A. Left Sidebar: Local AI Control &amp; Policy Document Manager", styles["H2"]))
    story.append(
        make_bullets(
            [
                "<b>Live System Telemetry:</b> Displays Ollama server reachability, active LLM selection (<font name='Courier'>qwen3:1.7b</font> / <font name='Courier'>qwen3:8b</font>), embedding model dimension (384-dim), and Qdrant collection point count.",
                "<b>2 GB Policy Ingestion Uploader:</b> Accepts <font name='Courier'>.txt</font>, <font name='Courier'>.pdf</font>, and <font name='Courier'>.md</font> files up to 2 GB via chunked 8 MB disk streaming, with path-traversal sanitization (<font name='Courier'>sanitize_filename</font>).",
                "<b>Policy Document Inspector &amp; Deletion:</b> Expand any indexed policy file (<font name='Courier'>POL-001-data-retention.txt</font>, <font name='Courier'>POL-002-ai-systems.txt</font>, <font name='Courier'>POL-003-vendor-security.txt</font>, etc.) to preview contents in-app or delete and rebuild the vector index cleanly via <font name='Courier'>safe_reset_collection</font>.",
            ],
            styles["Body"],
        )
    )

    story.append(Paragraph("B. Tab 1: Real-Time Compliance Audit &amp; Batch Clause Suite", styles["H2"]))
    story.append(
        make_bullets(
            [
                "<b>Single Regulation Audit (Dual Input Mode):</b> Toggle between <i>Direct Text Entry</i> and <i>Upload Document (PDF / TXT / MD)</i>.",
                "<b>Multi-PDF Comparison:</b> Uploading 2 or more PDFs exposes an interactive choice to either <i>Merge &amp; Audit All Uploaded Documents</i> in one pass or select <i>Audit: &lt;filename.pdf&gt;</i> individually without re-uploading.",
                "<b>Batch Regulatory Clause Audit Mode:</b> Evaluate pre-loaded statutory omnibus suites, custom <font name='Courier'>---</font>-separated clauses, or <i>multiple uploaded regulatory PDF/text files</i> in sequence with live progress bar, consolidated compliance percentage, and 1-click batch PDF export.",
                "<b>Audit Output Card (<font name='Courier'>render_compliance_report</font>):</b> Shows verdict banner, executive summary, verified verbatim policy quotations, discrepancy notes, remediation actions, and chunk retrieval timing.",
            ],
            styles["Body"],
        )
    )

    story.append(Paragraph("C. Tab 2: Audit History Tracker &amp; Multi-Format Export", styles["H2"]))
    story.append(
        make_bullets(
            [
                "<b>Persistent Audit Ledger:</b> Automatically logs every single and batch audit into <font name='Courier'>audit_history.db</font> (seeded with 3 realistic baseline audits on fresh startup via <font name='Courier'>seed_mock_history_if_empty</font>).",
                "<b>Search, Filter &amp; Management:</b> Filter by status (<font name='Courier'>ALL</font>, <font name='Courier'>NON_COMPLIANT</font>, <font name='Courier'>COMPLIANT</font>, <font name='Courier'>INSUFFICIENT_EVIDENCE</font>), keyword search across regulations/reasons, delete individual entries (<font name='Courier'>delete_audit_record</font>), or purge all logs.",
                "<b>1-Click Export Suite:</b> Export filtered histories to <b>PDF Executive Summary</b> (<font name='Courier'>export_audits_pdf</font>), <b>Single-Audit PDF Certificate</b> (<font name='Courier'>export_single_audit_pdf</font>), <b>CSV</b>, or <b>JSON</b>.",
            ],
            styles["Body"],
        )
    )

    story.append(Paragraph("D. Tab 3: Compliance Health Score &amp; Tab 4: Continuous Policy Drift Monitor", styles["H2"]))
    story.append(
        make_bullets(
            [
                "<b>Compliance Health Index (<font name='Courier'>calculate_health_score</font>):</b> Computes percentage of compliant evaluations and maps into 4 risk bands: <font name='Courier'>EXCELLENT (&gt;=90%)</font>, <font name='Courier'>MODERATE (&gt;=75%)</font>, <font name='Courier'>HIGH DRIFT RISK (&gt;=50%)</font>, and <font name='Courier'>CRITICAL (&lt;50%)</font>.",
                "<b>High-Risk Policy Matrix &amp; Trajectory:</b> Aggregates violation frequency per internal policy file and renders a 10-audit recent pass/fail trajectory stream.",
                "<b>Proactive Policy Drift Monitor:</b> Pre-loaded with emerging regulatory benchmarks (<i>Digital Privacy Act 2026</i>, <i>EU AI Act 2026</i>, <i>NIST CSF 2.0 Vendor MFA</i>) to flag <b>Critical Drift</b> before enforcement deadlines.",
            ],
            styles["Body"],
        )
    )

    story.append(Spacer(1, 4))

    # ------------------------------------------------------------------
    # SECTION 4: REPOSITORY STRUCTURE & KEY MODULES
    # ------------------------------------------------------------------
    story.append(Paragraph("4. Repository File &amp; Module Inventory", styles["H1"]))

    files_data = [
        [
            Paragraph("File / Path", styles["HeaderCell"]),
            Paragraph("Size / Scale", styles["HeaderCell"]),
            Paragraph("Purpose &amp; Implemented Functionality", styles["HeaderCell"]),
        ],
        [
            Paragraph("<font name='Courier'>ai_studio_code.py</font>", styles["CellBold"]),
            Paragraph("2,081 lines<br/>25 functions", styles["Cell"]),
            Paragraph(
                "Main Streamlit SaaS application: glassmorphic adaptive CSS, ingestion &amp; Qdrant indexer, full-corpus query engine, "
                "JSON parser/verifier, PDF/TXT extractor, Batch runner, and 4 dashboard tabs.",
                styles["Cell"],
            ),
        ],
        [
            Paragraph("<font name='Courier'>audit_db.py</font>", styles["CellBold"]),
            Paragraph("770 lines<br/>14 functions", styles["Cell"]),
            Paragraph(
                "SQLite database layer (<font name='Courier'>audit_history.db</font>), Windows-safe connection context manager, "
                "health score analytics, CSV/JSON serializers, ReportLab PDF certificate &amp; summary generators, and mock seeder.",
                styles["Cell"],
            ),
        ],
        [
            Paragraph("<font name='Courier'>desktop_app.py</font>", styles["CellBold"]),
            Paragraph("176 lines", styles["Cell"]),
            Paragraph(
                "Native desktop wrapper: enforces offline flags, auto-starts Ollama daemon, finds free port, runs Streamlit headless with "
                "2048 MB upload/message limits, and opens <font name='Courier'>pywebview</font>/Edge/Chrome app window.",
                styles["Cell"],
            ),
        ],
        [
            Paragraph("<font name='Courier'>start_app.bat</font>", styles["CellBold"]),
            Paragraph("21 lines", styles["Cell"]),
            Paragraph("Windows 1-click launcher: sets <font name='Courier'>HF_HUB_OFFLINE=1</font>, <font name='Courier'>TRANSFORMERS_OFFLINE=1</font>, activates <font name='Courier'>venv</font>, and launches <font name='Courier'>desktop_app.py</font>.", styles["Cell"]),
        ],
        [
            Paragraph("<font name='Courier'>.streamlit/config.toml</font>", styles["CellBold"]),
            Paragraph("15 lines", styles["Cell"]),
            Paragraph("Server configuration setting <font name='Courier'>maxUploadSize = 2048</font> and <font name='Courier'>maxMessageSize = 2048</font> (2 GB), CORS/XSRF security, and minimal toolbar.", styles["Cell"]),
        ],
        [
            Paragraph("<font name='Courier'>requirements.txt</font>", styles["CellBold"]),
            Paragraph("12 packages", styles["Cell"]),
            Paragraph("Pinned dependencies: <font name='Courier'>streamlit</font>, <font name='Courier'>llama-index-*</font>, <font name='Courier'>sentence-transformers</font>, <font name='Courier'>qdrant-client</font>, <font name='Courier'>pypdf</font>, <font name='Courier'>pywebview</font>, <font name='Courier'>reportlab</font>.", styles["Cell"]),
        ],
        [
            Paragraph("<font name='Courier'>policies/</font>", styles["CellBold"]),
            Paragraph("3 policy files", styles["Cell"]),
            Paragraph("Sample enterprise policy corpus: <font name='Courier'>POL-001-data-retention.txt</font>, <font name='Courier'>POL-002-ai-systems.txt</font>, <font name='Courier'>POL-003-vendor-security.txt</font>.", styles["Cell"]),
        ],
        [
            Paragraph("<font name='Courier'>tests/</font>", styles["CellBold"]),
            Paragraph("3 test modules<br/>22 tests total", styles["Cell"]),
            Paragraph(
                "<font name='Courier'>test_audit_db.py</font> (6 tests), <font name='Courier'>test_compliance_engine.py</font> (9 tests), and <font name='Courier'>test_pipeline.py</font> (7 tests).",
                styles["Cell"],
            ),
        ],
        [
            Paragraph("<font name='Courier'>docs/final/</font> &amp; Root Docs", styles["CellBold"]),
            Paragraph("4 Markdown + PDFs", styles["Cell"]),
            Paragraph(
                "<font name='Courier'>README.md</font>, <font name='Courier'>PROJECT_OVERVIEW.md</font>, <font name='Courier'>docs/final/PROJECT_PLAN.md</font>, <font name='Courier'>docs/final/VIVA_DEMO_GUIDE.md</font> (6-step script &amp; 15 viva Q&amp;As).",
                styles["Cell"],
            ),
        ],
    ]

    files_table = Table(files_data, colWidths=[1.65 * inch, 1.05 * inch, 4.5 * inch], repeatRows=1)
    files_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F766E")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([files_table, Spacer(1, 10)])

    # ------------------------------------------------------------------
    # SECTION 5: AUTOMATED VERIFICATION & TEST COVERAGE
    # ------------------------------------------------------------------
    story.append(Paragraph("5. Automated Test &amp; Verification Coverage", styles["H1"]))
    story.append(
        Paragraph(
            "Executed <font name='Courier'>.\\venv\\Scripts\\python.exe -m unittest discover tests</font> across all 3 test modules "
            "with result: <b>Ran 22 tests in 22.071s — OK (skipped=2)</b>. The 2 skipped tests correspond to live local Ollama daemon "
            "inference (<font name='Courier'>test_4_ollama_reachability</font> and <font name='Courier'>test_6_end_to_end_compliance</font>), "
            "which automatically skip cleanly when <font name='Courier'>ollama serve</font> is not running.",
            styles["Body"],
        )
    )

    tests_data = [
        [
            Paragraph("Test Suite", styles["HeaderCell"]),
            Paragraph("Test Count", styles["HeaderCell"]),
            Paragraph("Verified Behaviors", styles["HeaderCell"]),
        ],
        [
            Paragraph("<font name='Courier'>tests/test_audit_db.py</font>", styles["CellBold"]),
            Paragraph("6 Passed", styles["Cell"]),
            Paragraph("SQLite initialization &amp; indexes, CRUD save/get/delete, health score &amp; risk bands, CSV/JSON export, ReportLab single &amp; batch PDF byte generation, mock seeding.", styles["Cell"]),
        ],
        [
            Paragraph("<font name='Courier'>tests/test_compliance_engine.py</font>", styles["CellBold"]),
            Paragraph("9 Passed", styles["Cell"]),
            Paragraph("Filename sanitization, <font name='Courier'>format_file_size</font> (KB/MB/GB), <font name='Courier'>extract_text_from_file</font> (disk &amp; stream TXT/PDF), BGE embedding validation, JSON resilience, citation verifier, index metadata lifecycle, UI report rendering (normal &amp; malformed).", styles["Cell"]),
        ],
        [
            Paragraph("<font name='Courier'>tests/test_pipeline.py</font>", styles["CellBold"]),
            Paragraph("5 Passed<br/>2 Skipped (Ollama offline)", styles["Cell"]),
            Paragraph("Application imports, local BGE embedding generation, local Qdrant vector upsert/query, strict JSON parsing, zero cloud API verification (<font name='Courier'>test_7_privacy_cloud_verification</font>); Ollama live probes skip cleanly when offline.", styles["Cell"]),
        ],
    ]

    tests_table = Table(tests_data, colWidths=[1.95 * inch, 1.25 * inch, 4.0 * inch], repeatRows=1)
    tests_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#334155")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([tests_table, Spacer(1, 10)])

    # ------------------------------------------------------------------
    # SECTION 6: HOW TO LAUNCH & DEMO CHECKLIST
    # ------------------------------------------------------------------
    story.append(
        KeepTogether(
            [
                Paragraph("6. Quick Start &amp; Viva Presentation Checklist", styles["H1"]),
                make_bullets(
                    [
                        "<b>Prerequisite Model:</b> Ensure local Ollama has <font name='Courier'>qwen3:1.7b</font> available (<font name='Courier'>ollama pull qwen3:1.7b</font>).",
                        "<b>1-Click Startup:</b> Double-click <font name='Courier'>start_app.bat</font> (automatically sets offline env flags, probes/starts Ollama, and opens the standalone desktop window).",
                        "<b>Alternate Browser Launch:</b> Run <font name='Courier'>.\\venv\\Scripts\\streamlit.exe run ai_studio_code.py</font> in PowerShell.",
                        "<b>Live Viva Script:</b> Follow the 6-step demonstration sequence and 15 Q&amp;A talking points in <font name='Courier'>docs/final/VIVA_DEMO_GUIDE.md</font>.",
                    ],
                    styles["Body"],
                ),
            ]
        )
    )

    doc.build(story, onFirstPage=add_header_footer, onLaterPages=add_header_footer)
    print(f"[OK] Generated PDF report at: {OUTPUT_PDF}")


if __name__ == "__main__":
    build_report()
