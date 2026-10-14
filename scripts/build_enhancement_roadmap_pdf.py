from pathlib import Path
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
    ListFlowable,
    ListItem,
    PageBreak,
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT = BASE_DIR.parent / "docs" / "final" / "AI_Compliance_Enhancement_Roadmap_Vansh_Suchitra.pdf"

def bullets(items, styles):
    return ListFlowable(
        [ListItem(Paragraph(item, styles["Body"]), bulletColor=colors.black) for item in items],
        bulletType="bullet",
        start="circle",
        leftIndent=18,
    )

def numbers(items, styles):
    return ListFlowable(
        [ListItem(Paragraph(item, styles["Body"])) for item in items],
        bulletType="1",
        leftIndent=18,
    )

def build_enhancement_pdf():
    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=letter,
        rightMargin=0.75 * inch,
        leftMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )

    base = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle(
            "CustomTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=18,
            textColor=colors.HexColor("#1F4D78"),
            alignment=1,
            spaceAfter=8,
        ),
        "Meta": ParagraphStyle(
            "Meta",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10.5,
            alignment=1,
            spaceAfter=2,
        ),
        "H1": ParagraphStyle(
            "H1",
            parent=base["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=14,
            textColor=colors.HexColor("#2E74B5"),
            spaceBefore=10,
            spaceAfter=5,
        ),
        "H2": ParagraphStyle(
            "H2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11.5,
            textColor=colors.HexColor("#2E74B5"),
            spaceBefore=7,
            spaceAfter=4,
        ),
        "Body": ParagraphStyle(
            "Body",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=10.5,
            leading=13,
            spaceAfter=6,
        ),
        "Cell": ParagraphStyle(
            "Cell",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.4,
            leading=10,
            spaceAfter=0,
        ),
        "CellBold": ParagraphStyle(
            "CellBold",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=8.4,
            leading=10,
            spaceAfter=0,
        ),
        "Highlight": ParagraphStyle(
            "Highlight",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            textColor=colors.HexColor("#D9534F"),
            spaceAfter=6,
        ),
    }

    story = [
        Paragraph("AI Compliance & Policy Drift Monitor", styles["Title"]),
        Paragraph("Enhancement & Upgrade Roadmap", styles["Title"]),
        Spacer(1, 5),
        Paragraph("Student Names: Vansh and Suchitra | Roll Numbers: Vansh - 2025a6r057, Suchitra - 2025a6r052", styles["Meta"]),
        Paragraph("Course: CSE AI&amp;ML, MDC-AI-301 2025", styles["Meta"]),
        Paragraph("Project Phase 2: Engineering Enhancement & Innovation", styles["Meta"]),
        Spacer(1, 10),

        # Section 1
        Paragraph("1. Executive Summary", styles["H1"]),
        Paragraph("This document outlines potential enhancements for the AI Compliance & Policy Drift Monitor to transform it from a basic compliance checker into a comprehensive compliance monitoring platform. We analyze 5 core enhancement options and provide a recommended roadmap to maximize business value and competitive differentiation.", styles["Body"]),
        Spacer(1, 8),

        # Section 2
        Paragraph("2. What Makes This Project Unique", styles["H1"]),
        Paragraph("<b>Current Strengths:</b>", styles["Highlight"]),
        bullets([
            "Semantic Search: Understands meaning, not just keywords - catches nuanced conflicts others miss",
            "Zero Setup: Local Qdrant database - no cloud subscriptions or data privacy concerns",
            "AI-Powered Analysis: Provides reasoning, not just yes/no answers",
            "Open Format: Works with any text-based policy",
            "Cost-Effective: Free Google Gemini API + local database = minimal costs",
        ], styles),
        Paragraph("<b>However, many compliance tools offer similar features. To stand out, we must add features competitors don't have.</b>", styles["Body"]),
        Spacer(1, 8),

        # Section 3
        Paragraph("3. Enhancement Option Analysis", styles["H1"]),
        Paragraph("3.1 Option A: Policy Drift Monitor - Real-Time Alerts", styles["H2"]),
        bullets([
            "<b>What:</b> Automatically monitors when NEW regulations come out and alerts users of conflicts",
            "<b>Unique Factor:</b> Proactive (competitors are reactive - check when you want)",
            "<b>User Benefit:</b> Never miss a regulation that affects your policies",
            "<b>Technical:</b> Regulatory feed + background monitoring + email/in-app alerts",
            "<b>Effort:</b> 3-4 hours | <b>ROI:</b> Very High",
        ], styles),
        Spacer(1, 6),

        Paragraph("3.2 Option B: Compliance Health Score - Dashboard", styles["H2"]),
        bullets([
            "<b>What:</b> Shows overall compliance % (e.g., 82% Compliant) with breakdowns by category",
            "<b>Unique Factor:</b> Executive dashboard (one-page overview, not raw checklists)",
            "<b>User Benefit:</b> Execs and teams see compliance health at a glance",
            "<b>Technical:</b> SQLite audit history + score calculation + Streamlit charts",
            "<b>Effort:</b> 2-3 hours | <b>ROI:</b> High",
        ], styles),
        Spacer(1, 6),

        Paragraph("3.3 Option C: Smart Policy Generator - AI Auto-Draft", styles["H2"]),
        bullets([
            "<b>What:</b> User pastes regulation → App generates compliant draft policy",
            "<b>Unique Factor:</b> Shifts from 'is this compliant?' to 'write compliant policies for me'",
            "<b>User Benefit:</b> Lawyers don't write from scratch, AI drafts then they review",
            "<b>Technical:</b> Reverse prompt engineering + template library + edit interface",
            "<b>Effort:</b> 4-5 hours | <b>ROI:</b> Very High",
        ], styles),
        Spacer(1, 6),

        Paragraph("3.4 Option D: Impact Analysis - What-If Scenarios", styles["H2"]),
        bullets([
            "<b>What:</b> 'If we change data retention to 30 days, which regulations comply?'",
            "<b>Unique Factor:</b> Test policy changes before implementing them",
            "<b>User Benefit:</b> Reduce policy update mistakes and unintended side effects",
            "<b>Technical:</b> Scenario simulation + policy version testing + comparison UI",
            "<b>Effort:</b> 4-5 hours | <b>ROI:</b> High",
        ], styles),
        Spacer(1, 6),

        Paragraph("3.5 Option E: Industry Templates &amp; Onboarding", styles["H2"]),
        bullets([
            "<b>What:</b> New user picks industry (Healthcare/Finance/E-commerce/SaaS) → Pre-load templates",
            "<b>Unique Factor:</b> Plug-and-play compliance - copy/paste from templates",
            "<b>User Benefit:</b> 10-minute setup instead of manual policy building",
            "<b>Technical:</b> Template library + industry database + quick-start UI",
            "<b>Effort:</b> 2-3 hours | <b>ROI:</b> High (for onboarding speed)",
        ], styles),

        PageBreak(),

        # Section 4
        Paragraph("4. Comparison Matrix", styles["H1"]),
    ]

    comparison = Table(
        [
            ["Option", "Effort", "ROI", "Difficulty", "Uniqueness", "Recommendation"],
            ["A: Drift Monitor", "3-4h", "Very High", "Medium", "Very High", "⭐⭐⭐⭐⭐"],
            ["B: Health Score", "2-3h", "High", "Easy", "High", "⭐⭐⭐⭐⭐"],
            ["C: Policy Generator", "4-5h", "Very High", "Hard", "Very High", "⭐⭐⭐⭐"],
            ["D: Impact Analysis", "4-5h", "High", "Hard", "High", "⭐⭐⭐⭐"],
            ["E: Templates", "2-3h", "Medium-High", "Easy", "Medium", "⭐⭐⭐"],
        ],
        colWidths=[1.0 * inch, 0.8 * inch, 0.8 * inch, 0.8 * inch, 0.9 * inch, 1.2 * inch],
    )
    comparison.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F4F7")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B8C2CC")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]))
    story.extend([comparison, Spacer(1, 10)])

    # Section 5
    story.extend([
        Paragraph("5. RECOMMENDED STRATEGY: The Winning Combo", styles["H1"]),
        Paragraph("<b>Combine Option B (Health Score) + Option A (Drift Monitor)</b>", styles["Highlight"]),
        Spacer(1, 5),

        Paragraph("Why This Combination?", styles["H2"]),
        bullets([
            "<b>Uniqueness:</b> No competitor has a compliance monitoring platform with alerts + scoring",
            "<b>Ease of Use:</b> Single dashboard shows everything (not scattered features)",
            "<b>Business Value:</b> Shifts from manual checking → automatic monitoring",
            "<b>Team Appeal:</b> Execs love dashboards; compliance teams love alerts",
            "<b>Timeline:</b> ~5-6 hours total (achievable for Phase 2)",
        ], styles),

        Paragraph("Competitive Positioning", styles["H2"]),
        Paragraph("<b>Current:</b> 'AI tool that checks if regulations match your policies'", styles["Body"]),
        Paragraph("<i>Problem: Generic, many tools do this</i>", styles["Body"]),
        Spacer(1, 3),
        Paragraph("<b>With Combo:</b> 'Continuous AI compliance monitoring platform that alerts when regulations change, scores compliance health, and recommends priority updates'", styles["Body"]),
        Paragraph("<i>Solution: Unique, proactive, actionable ✓</i>", styles["Body"]),
        Spacer(1, 8),

        Paragraph("6. Implementation Roadmap", styles["H1"]),
    ])

    roadmap = Table(
        [
            [Paragraph("Phase", styles["CellBold"]), Paragraph("Timeline", styles["CellBold"]), Paragraph("Deliverables", styles["CellBold"]), Paragraph("Status", styles["CellBold"])],
            [
                Paragraph("Phase 1: Foundation", styles["Cell"]),
                Paragraph("Week 1", styles["Cell"]),
                Paragraph("Audit history SQLite database + schema", styles["Cell"]),
                Paragraph("Complete", styles["Cell"]),
            ],
            [
                Paragraph("Phase 2A: Health Score", styles["Cell"]),
                Paragraph("Week 2-3", styles["Cell"]),
                Paragraph("Calculate % compliance, breakdown by policy, Streamlit UI", styles["Cell"]),
                Paragraph("In Progress", styles["Cell"]),
            ],
            [
                Paragraph("Phase 2B: Drift Monitor", styles["Cell"]),
                Paragraph("Week 3-4", styles["Cell"]),
                Paragraph("Regulatory feed integration, alert system, notifications", styles["Cell"]),
                Paragraph("Planned", styles["Cell"]),
            ],
            [
                Paragraph("Phase 3: Polish", styles["Cell"]),
                Paragraph("Week 5", styles["Cell"]),
                Paragraph("Testing, documentation, demo flow", styles["Cell"]),
                Paragraph("Planned", styles["Cell"]),
            ],
        ],
        colWidths=[1.3 * inch, 1.0 * inch, 2.5 * inch, 1.2 * inch],
    )
    roadmap.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F4F7")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B8C2CC")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.4),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.extend([roadmap, Spacer(1, 8)])

    # Section 7
    story.extend([
        Paragraph("7. Key Features to Implement", styles["H1"]),

        Paragraph("Health Score Dashboard (Option B)", styles["H2"]),
        bullets([
            "Overall compliance percentage (e.g., 82% Compliant)",
            "Breakdown by policy category (Data, AI, Security, etc.)",
            "Compliance trend over time (line chart)",
            "Risk matrix (which policies pose highest risk?)",
            "Auto-recommendations (prioritize updating POL-002, fixes 3 conflicts)",
            "Export dashboard as PDF/PNG",
        ], styles),
        Spacer(1, 6),

        Paragraph("Drift Monitor Alerts (Option A)", styles["H2"]),
        bullets([
            "Regulatory database or feed (GDPR, CCPA, HIPAA, industry-specific)",
            "Background job checks new regulations hourly",
            "Alert when new regulation affects current policies",
            "Priority level (High/Medium/Low impact)",
            "In-app notifications + optional email alerts",
            "Alert history dashboard",
        ], styles),
    ])

    story.append(PageBreak())

    # Section 8
    story.extend([
        Paragraph("8. Making It Easy to Use", styles["H1"]),
        Paragraph("Beyond the core features, here are UX improvements:", styles["Body"]),
        bullets([
            "Auto-fetch regulations from regulatory databases (not manual paste)",
            "One-click templates for common industries (Healthcare, Finance, etc.)",
            "Compliance summary in 3 seconds (executive summary view)",
            "Export everything (PDF, CSV, JSON)",
            "Set compliance goals ('I want 95% compliance by Q4')",
            "Progress tracking toward goals",
            "Searchable policy library (find 'data retention' across all policies)",
            "Version control for policies (track changes over time)",
        ], styles),
        Spacer(1, 8),

        Paragraph("9. What Makes This Project Stand Out", styles["H1"]),
        Paragraph("<b>Before Enhancement:</b>", styles["Highlight"]),
        Paragraph("Generic compliance checking tool (many competitors)", styles["Body"]),
        Spacer(1, 4),
        Paragraph("<b>After Enhancement (Health Score + Drift Monitor):</b>", styles["Highlight"]),
        bullets([
            "Proactive compliance monitoring (not reactive)",
            "Executive dashboard (business-friendly, not technical)",
            "Automatic regulatory tracking (saves hours of manual work)",
            "Compliance scoring (makes compliance measurable)",
            "Trend analysis (track improvement over time)",
        ], styles),
        Paragraph("<b>Business Pitch:</b> 'Know your compliance health at a glance. Never miss a regulation change again. Get automated alerts when new regulations affect your policies.'", styles["Body"]),
        Spacer(1, 8),

        Paragraph("10. Recommended Next Steps", styles["H1"]),
        numbers([
            "Finalize Phase 2 approach: Build Health Score + Drift Monitor (Recommended) or choose alternative",
            "Set up SQLite audit history database (foundation for both features)",
            "Implement Health Score calculation and Streamlit UI",
            "Integrate regulatory feed and alert system",
            "Test end-to-end with sample regulations",
            "Create demo flow and presentation",
            "Prepare documentation for viva",
        ], styles),
        Spacer(1, 8),

        Paragraph("11. Success Criteria", styles["H1"]),
        Paragraph("Phase 2 will be successful if:", styles["Body"]),
        bullets([
            "✅ Audit history is saved and retrievable",
            "✅ Compliance health score is calculated correctly",
            "✅ Dashboard displays score with trends",
            "✅ Alerts trigger when regulations affect policies",
            "✅ UI is intuitive and works smoothly",
            "✅ All features can be demonstrated in viva",
            "✅ Both team members can explain the implementation",
            "✅ Project runs without errors on sample data",
        ], styles),
    ])

    doc.build(story)
    return str(OUTPUT)


if __name__ == "__main__":
    path = build_enhancement_pdf()
    print(f"PDF generated: {path}")
