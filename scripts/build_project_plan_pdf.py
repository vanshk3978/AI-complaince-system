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
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUT = BASE_DIR.parent / "docs" / "final" / "AI_Compliance_Policy_Drift_Monitor_Vansh_Suchitra_CSE_AIML_MDC-AI-301_2025_Artificial_Intelligence_and_Machine_Learning.pdf"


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


def build_pdf():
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
            fontSize=8.6,
            leading=10.5,
            spaceAfter=0,
        ),
        "CellBold": ParagraphStyle(
            "CellBold",
            parent=base["BodyText"],
            fontName="Helvetica-Bold",
            fontSize=8.6,
            leading=10.5,
            spaceAfter=0,
        ),
    }

    story = [
        Paragraph("AI Compliance & Policy Drift Monitor", styles["Title"]),
        Paragraph("Student Names: Vansh and Suchitra", styles["Meta"]),
        Paragraph("Roll Numbers: Vansh - 2025a6r057, Suchitra - 2025a6r052", styles["Meta"]),
        Paragraph("Class and Section: CSE AI&amp;ML", styles["Meta"]),
        Paragraph("Course Name: MDC-AI-301 2025 - Artificial Intelligence and Machine Learning", styles["Meta"]),
        Spacer(1, 10),
        Paragraph("Project Plan", styles["Title"]),
        Paragraph("Prepared for: Sidharth | Submission: 3rd Semester Project", styles["Meta"]),
        Spacer(1, 8),
        Paragraph("1. Project Summary", styles["H1"]),
        Paragraph("The AI Compliance & Policy Drift Monitor is a Streamlit application that checks whether internal company policies match new regulations. The app reads policy documents, stores them in a vector database, retrieves the most relevant policy sections, and uses Gemini AI to generate a compliance result.", styles["Body"]),
        Paragraph("Our work is divided into two main phases: first, understanding and explaining the existing codebase for the technical viva; second, adding one useful engineering enhancement to improve the MVP.", styles["Body"]),
        Paragraph("<b>Chosen enhancement:</b> Option B - Audit History Tracker", styles["Body"]),
        Paragraph("2. Phase 1: Code Comprehension & Technical Viva", styles["H1"]),
        Paragraph("Before modifying the application, we will study the current codebase and prepare to explain how it works.", styles["Body"]),
        Paragraph("2.1 Ingestion Pipeline", styles["H2"]),
        bullets([
            "Policy files are stored in the policies folder or uploaded from the Streamlit sidebar.",
            "The app reads these files using LlamaIndex.",
            "Large documents are divided into smaller chunks before indexing.",
            "Chunk size decides how much text is stored in one searchable unit.",
            "Chunk overlap keeps some repeated text between chunks so important meaning is not lost.",
        ], styles),
        Paragraph("Simple explanation: the app breaks big policy files into smaller meaningful parts so they can be searched more accurately.", styles["Body"]),
        Paragraph("2.2 Vector Database and Search", styles["H2"]),
        bullets([
            "Each policy chunk is converted into a numerical vector using Gemini embeddings.",
            "These vectors are saved locally in Qdrant under the qdrant_db folder.",
            "When a new regulation is entered, it is also converted into a vector.",
            "Qdrant compares the regulation vector with stored policy vectors and returns the most similar policy sections.",
            "This is semantic search, meaning it searches by meaning instead of only matching exact words.",
        ], styles),
        Paragraph("Simple explanation: the app does not work like normal keyword search. It searches for policy text that has a similar meaning to the new regulation.", styles["Body"]),
        Paragraph("2.3 Deterministic Prompting and JSON Output", styles["H2"]),
        bullets([
            "The app expects fields like status, conflicting_text, reason, and recommended_action.",
            "The AI must return strict JSON so the Streamlit UI can read and display the result correctly.",
            "A zero-temperature or low-temperature setting helps keep the output stable and predictable.",
            "The UI uses the status field to show whether the policy is compliant or non-compliant.",
        ], styles),
        Paragraph("Simple explanation: the AI must answer in a fixed format so the app can understand the result without confusion.", styles["Body"]),
        Paragraph("3. Phase 2: Core Engineering Enhancement", styles["H1"]),
        Paragraph("Chosen Enhancement: Audit History Tracker", styles["H2"]),
        Paragraph("Currently, the app shows the result of a compliance check, but it does not provide a proper dashboard to review previous checks. We will improve the application by adding an Audit History Tracker.", styles["Body"]),
        bullets([
            "Save every compliance check.",
            "Store the result in a local database.",
            "Show previous audit results in a dashboard.",
            "Allow filtering by compliant and non-compliant results.",
            "Allow users to review old findings and recommendations.",
        ], styles),
        Paragraph("Why This Enhancement Is Useful", styles["H2"]),
        Paragraph("Compliance work is not only about checking one regulation once. Teams need records of past checks so they can track policy drift over time. The Audit History Tracker makes the project more practical because users can see what was checked earlier, what issues were found, and what actions were recommended.", styles["Body"]),
        Paragraph("Planned Technical Approach", styles["H2"]),
        Paragraph("We will use a local SQLite database named audit_history.db. Each saved audit can include date and time, regulation text, compliance status, conflicting policy text, AI-generated reason, recommended action, model used, and number of vectors stored during the check.", styles["Body"]),
        Paragraph("4. Timeline", styles["H1"]),
    ]

    timeline = Table(
        [
            ["Week", "Work Planned", "Output"],
            ["Week 1", "Study existing codebase", "Understand app structure, files, and workflow"],
            ["Week 2", "Prepare technical viva explanation", "Explain ingestion, vector search, Qdrant, and JSON prompting"],
            ["Week 3", "Build audit history database", "SQLite table and functions to save/read audits"],
            ["Week 4", "Build dashboard UI", "Audit history dashboard with filters and details"],
            ["Week 5", "Testing and improvements", "Test saving, viewing, filtering, and error handling"],
            ["Week 6", "Final preparation", "Documentation, screenshots, demo flow, and viva practice"],
        ],
        colWidths=[0.75 * inch, 2.1 * inch, 3.65 * inch],
    )
    timeline.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F4F7")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B8C2CC")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.extend([timeline, Spacer(1, 8), Paragraph("5. Team Responsibilities", styles["H1"])])

    resp = Table(
        [
            [Paragraph("Member", styles["CellBold"]), Paragraph("Responsibilities", styles["CellBold"])],
            [
                Paragraph("Vansh", styles["Cell"]),
                Paragraph("Understand the main application flow, Streamlit UI, Qdrant vector search, integration of audit history, and final demo preparation.", styles["Cell"]),
            ],
            [
                Paragraph("Suchitra", styles["Cell"]),
                Paragraph("Understand ingestion, chunking, deterministic JSON prompting, audit database testing, documentation, and viva notes.", styles["Cell"]),
            ],
        ],
        colWidths=[1.0 * inch, 5.5 * inch],
    )
    resp.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F2F4F7")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B8C2CC")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.8),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.extend([
        resp,
        Paragraph("Both members will be able to explain the complete project, but each member will take primary responsibility for the areas listed above.", styles["Body"]),
        Paragraph("6. Demo Flow", styles["H1"]),
        numbers([
            "Show how policy files are uploaded or stored in the policies folder.",
            "Rebuild the vector index.",
            "Show how the app searches relevant policy sections using Qdrant.",
            "Check a new regulation for compliance.",
            "Explain how the AI returns a structured JSON result.",
            "Show how the new Audit History Tracker saves and displays previous checks.",
        ], styles),
        Paragraph("7. Expected Final Outcome", styles["H1"]),
        bullets([
            "A working AI Compliance & Policy Drift Monitor application.",
            "A clear explanation of the existing codebase.",
            "An Audit History Tracker enhancement.",
            "A dashboard for previous compliance checks.",
            "Testing evidence and screenshots.",
            "Viva-ready documentation for both team members.",
        ], styles),
    ])

    doc.build(story)
    print(OUTPUT)


if __name__ == "__main__":
    build_pdf()
