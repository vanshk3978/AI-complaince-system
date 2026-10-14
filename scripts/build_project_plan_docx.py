from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


BASE_DIR = Path(__file__).resolve().parent
OUTPUT = BASE_DIR.parent / "docs" / "final" / "AI_Compliance_Policy_Drift_Monitor_Vansh_Suchitra_CSE_AIML_MDC-AI-301_2025_Artificial_Intelligence_and_Machine_Learning.docx"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_text(cell, text, bold=False):
    cell.text = ""
    paragraph = cell.paragraphs[0]
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.name = "Calibri"
    run.font.size = Pt(10)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def add_heading(doc, text, level=1):
    paragraph = doc.add_heading(text, level=level)
    paragraph.paragraph_format.space_before = Pt(10)
    paragraph.paragraph_format.space_after = Pt(4)
    return paragraph


def add_bullets(doc, items):
    for item in items:
        paragraph = doc.add_paragraph(style="List Bullet")
        paragraph.paragraph_format.space_after = Pt(2)
        paragraph.add_run(item)


def add_numbered(doc, items):
    for item in items:
        paragraph = doc.add_paragraph(style="List Number")
        paragraph.paragraph_format.space_after = Pt(2)
        paragraph.add_run(item)


def add_paragraph(doc, text, bold_prefix=None):
    paragraph = doc.add_paragraph()
    paragraph.paragraph_format.space_after = Pt(6)
    if bold_prefix and text.startswith(bold_prefix):
        run = paragraph.add_run(bold_prefix)
        run.bold = True
        paragraph.add_run(text[len(bold_prefix):])
    else:
        paragraph.add_run(text)
    return paragraph


def build_doc():
    doc = Document()

    section = doc.sections[0]
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)
    normal.paragraph_format.line_spacing = 1.1
    normal.paragraph_format.space_after = Pt(6)

    for style_name, size, color in [
        ("Heading 1", 16, RGBColor(46, 116, 181)),
        ("Heading 2", 13, RGBColor(46, 116, 181)),
        ("Heading 3", 12, RGBColor(31, 77, 120)),
    ]:
        style = styles[style_name]
        style.font.name = "Calibri"
        style.font.size = Pt(size)
        style.font.color.rgb = color
        style.font.bold = True

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(8)
    run = title.add_run("AI Compliance & Policy Drift Monitor")
    run.bold = True
    run.font.name = "Calibri"
    run.font.size = Pt(18)
    run.font.color.rgb = RGBColor(31, 77, 120)

    identity_lines = [
        "Student Names: Vansh and Suchitra",
        "Roll Numbers: Vansh - 2025a6r057, Suchitra - 2025a6r052",
        "Class and Section: CSE AI&ML",
        "Course Name: MDC-AI-301 2025 - Artificial Intelligence and Machine Learning",
    ]
    for line in identity_lines:
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        paragraph.paragraph_format.space_after = Pt(2)
        run = paragraph.add_run(line)
        run.font.size = Pt(11)

    doc.add_paragraph()
    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("Project Plan")
    run.bold = True
    run.font.size = Pt(14)

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.add_run("Prepared for: Sidharth | Submission: 3rd Semester Project")

    add_heading(doc, "1. Project Summary")
    add_paragraph(
        doc,
        "The AI Compliance & Policy Drift Monitor is a Streamlit application that checks whether internal company policies match new regulations. The app reads policy documents, stores them in a vector database, retrieves the most relevant policy sections, and uses Gemini AI to generate a compliance result.",
    )
    add_paragraph(
        doc,
        "Our work is divided into two main phases: first, understanding and explaining the existing codebase for the technical viva; second, adding one useful engineering enhancement to improve the MVP.",
    )
    add_paragraph(doc, "Chosen enhancement: Option B - Audit History Tracker", bold_prefix="Chosen enhancement:")

    add_heading(doc, "2. Phase 1: Code Comprehension & Technical Viva")
    add_paragraph(doc, "Before modifying the application, we will study the current codebase and prepare to explain how it works.")

    add_heading(doc, "2.1 Ingestion Pipeline", level=2)
    add_bullets(
        doc,
        [
            "Policy files are stored in the policies folder or uploaded from the Streamlit sidebar.",
            "The app reads these files using LlamaIndex.",
            "Large documents are divided into smaller chunks before indexing.",
            "Chunk size decides how much text is stored in one searchable unit.",
            "Chunk overlap keeps some repeated text between chunks so important meaning is not lost.",
        ],
    )
    add_paragraph(doc, "Simple explanation: the app breaks big policy files into smaller meaningful parts so they can be searched more accurately.")

    add_heading(doc, "2.2 Vector Database and Search", level=2)
    add_bullets(
        doc,
        [
            "Each policy chunk is converted into a numerical vector using Gemini embeddings.",
            "These vectors are saved locally in Qdrant under the qdrant_db folder.",
            "When a new regulation is entered, it is also converted into a vector.",
            "Qdrant compares the regulation vector with stored policy vectors and returns the most similar policy sections.",
            "This is semantic search, meaning it searches by meaning instead of only matching exact words.",
        ],
    )
    add_paragraph(doc, "Simple explanation: the app does not work like normal keyword search. It searches for policy text that has a similar meaning to the new regulation.")

    add_heading(doc, "2.3 Deterministic Prompting and JSON Output", level=2)
    add_bullets(
        doc,
        [
            "The app expects fields like status, conflicting_text, reason, and recommended_action.",
            "The AI must return strict JSON so the Streamlit UI can read and display the result correctly.",
            "A zero-temperature or low-temperature setting helps keep the output stable and predictable.",
            "The UI uses the status field to show whether the policy is compliant or non-compliant.",
        ],
    )
    add_paragraph(doc, "Simple explanation: the AI must answer in a fixed format so the app can understand the result without confusion.")

    add_heading(doc, "3. Phase 2: Core Engineering Enhancement")
    add_heading(doc, "Chosen Enhancement: Audit History Tracker", level=2)
    add_paragraph(
        doc,
        "Currently, the app shows the result of a compliance check, but it does not provide a proper dashboard to review previous checks. We will improve the application by adding an Audit History Tracker.",
    )
    add_bullets(
        doc,
        [
            "Save every compliance check.",
            "Store the result in a local database.",
            "Show previous audit results in a dashboard.",
            "Allow filtering by compliant and non-compliant results.",
            "Allow users to review old findings and recommendations.",
        ],
    )

    add_heading(doc, "Why This Enhancement Is Useful", level=2)
    add_paragraph(
        doc,
        "Compliance work is not only about checking one regulation once. Teams need records of past checks so they can track policy drift over time. The Audit History Tracker makes the project more practical because users can see what was checked earlier, what issues were found, and what actions were recommended.",
    )

    add_heading(doc, "Planned Technical Approach", level=2)
    add_paragraph(doc, "We will use a local SQLite database named audit_history.db.")
    add_bullets(
        doc,
        [
            "Date and time of audit.",
            "Regulation text or summary.",
            "Compliance status.",
            "Conflicting policy text.",
            "AI-generated reason.",
            "Recommended action.",
            "Model used.",
            "Number of vectors stored during the check.",
        ],
    )
    add_paragraph(doc, "The Streamlit UI will include a new dashboard section where users can view saved audit records.")

    add_heading(doc, "4. Timeline")
    table = doc.add_table(rows=1, cols=3)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    headers = ["Week", "Work Planned", "Output"]
    for idx, header in enumerate(headers):
        set_cell_text(table.rows[0].cells[idx], header, bold=True)
        set_cell_shading(table.rows[0].cells[idx], "F2F4F7")
    timeline_rows = [
        ("Week 1", "Study existing codebase", "Understand app structure, files, and workflow"),
        ("Week 2", "Prepare technical viva explanation", "Explain ingestion, vector search, Qdrant, and JSON prompting"),
        ("Week 3", "Build audit history database", "SQLite table and functions to save/read audits"),
        ("Week 4", "Build dashboard UI", "Audit history dashboard with filters and details"),
        ("Week 5", "Testing and improvements", "Test saving, viewing, filtering, and error handling"),
        ("Week 6", "Final preparation", "Documentation, screenshots, demo flow, and viva practice"),
    ]
    for row in timeline_rows:
        cells = table.add_row().cells
        for idx, value in enumerate(row):
            set_cell_text(cells[idx], value)

    add_heading(doc, "5. Team Responsibilities")
    resp_table = doc.add_table(rows=1, cols=2)
    resp_table.alignment = WD_TABLE_ALIGNMENT.CENTER
    resp_table.style = "Table Grid"
    for idx, header in enumerate(["Member", "Responsibilities"]):
        set_cell_text(resp_table.rows[0].cells[idx], header, bold=True)
        set_cell_shading(resp_table.rows[0].cells[idx], "F2F4F7")
    rows = [
        (
            "Vansh",
            "Understand the main application flow, Streamlit UI, Qdrant vector search, integration of audit history, and final demo preparation.",
        ),
        (
            "Suchitra",
            "Understand ingestion, chunking, deterministic JSON prompting, audit database testing, documentation, and viva notes.",
        ),
    ]
    for row in rows:
        cells = resp_table.add_row().cells
        set_cell_text(cells[0], row[0])
        set_cell_text(cells[1], row[1])
    add_paragraph(doc, "Both members will be able to explain the complete project, but each member will take primary responsibility for the areas listed above.")

    add_heading(doc, "6. Demo Flow")
    add_numbered(
        doc,
        [
            "Show how policy files are uploaded or stored in the policies folder.",
            "Rebuild the vector index.",
            "Show how the app searches relevant policy sections using Qdrant.",
            "Check a new regulation for compliance.",
            "Explain how the AI returns a structured JSON result.",
            "Show how the new Audit History Tracker saves and displays previous checks.",
        ],
    )

    add_heading(doc, "7. Expected Final Outcome")
    add_bullets(
        doc,
        [
            "A working AI Compliance & Policy Drift Monitor application.",
            "A clear explanation of the existing codebase.",
            "An Audit History Tracker enhancement.",
            "A dashboard for previous compliance checks.",
            "Testing evidence and screenshots.",
            "Viva-ready documentation for both team members.",
        ],
    )

    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build_doc()
