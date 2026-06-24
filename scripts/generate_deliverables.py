from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt
from pptx import Presentation
from pptx.util import Inches, Pt as PptPt


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DELIVERABLE_DIR = PROJECT_ROOT / "deliverables"
REPORT_MD = DELIVERABLE_DIR / "股票价格预测与投资决策系统项目报告.md"
PPT_MD = DELIVERABLE_DIR / "股票价格预测与投资决策系统答辩PPT.md"
REPORT_DOCX = DELIVERABLE_DIR / "股票价格预测与投资决策系统项目报告.docx"
PPT_PPTX = DELIVERABLE_DIR / "股票价格预测与投资决策系统答辩PPT.pptx"


def _set_doc_font(document: Document) -> None:
    styles = document.styles
    for style_name in ["Normal", "Heading 1", "Heading 2", "Heading 3"]:
        style = styles[style_name]
        style.font.name = "宋体"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
    styles["Normal"].font.size = Pt(12)


def _flush_table(document: Document, table_lines: list[str]) -> None:
    if not table_lines:
        return
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in table_lines
        if "|" in line
    ]
    if len(rows) < 2:
        for line in table_lines:
            document.add_paragraph(line)
        table_lines.clear()
        return
    if set(rows[1]) == {"---:"} or all(cell.replace("-", "").replace(":", "") == "" for cell in rows[1]):
        rows.pop(1)
    table = document.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for row_idx, row in enumerate(rows):
        for col_idx, value in enumerate(row):
            table.cell(row_idx, col_idx).text = value
    table_lines.clear()


def generate_report_docx() -> None:
    document = Document()
    _set_doc_font(document)

    table_buffer: list[str] = []
    for raw_line in REPORT_MD.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip()
        if not line:
            _flush_table(document, table_buffer)
            document.add_paragraph("")
            continue
        if line.startswith("|"):
            table_buffer.append(line)
            continue
        _flush_table(document, table_buffer)

        if line.startswith("# "):
            document.add_heading(line[2:].strip(), level=0)
        elif line.startswith("## "):
            document.add_heading(line[3:].strip(), level=1)
        elif line.startswith("### "):
            document.add_heading(line[4:].strip(), level=2)
        elif line.startswith("- "):
            document.add_paragraph(line[2:].strip(), style="List Bullet")
        elif line.startswith("```"):
            continue
        else:
            document.add_paragraph(line)

    _flush_table(document, table_buffer)
    document.save(REPORT_DOCX)


def generate_pptx() -> None:
    presentation = Presentation()
    slides: list[dict[str, object]] = []
    current_slide: dict[str, object] | None = None
    title_text = ""

    for raw_line in PPT_MD.read_text(encoding="utf-8").splitlines():
        line = raw_line.rstrip()
        if line.startswith("# "):
            title_text = line[2:].strip()
            continue
        if line.startswith("## "):
            if current_slide is not None:
                slides.append(current_slide)
            current_slide = {"title": line[3:].strip(), "body": []}
            continue
        if current_slide is None or not line:
            continue
        if line.startswith("- "):
            current_slide["body"].append(line[2:].strip())
        else:
            current_slide["body"].append(line)

    if current_slide is not None:
        slides.append(current_slide)

    title_slide = presentation.slides.add_slide(presentation.slide_layouts[0])
    title_slide.shapes.title.text = title_text
    title_slide.placeholders[1].text = "机器学习平台开发训练项目答辩材料"

    for item in slides:
        slide = presentation.slides.add_slide(presentation.slide_layouts[1])
        slide.shapes.title.text = str(item["title"])
        text_frame = slide.placeholders[1].text_frame
        text_frame.clear()
        for index, paragraph_text in enumerate(item["body"]):
            paragraph = text_frame.paragraphs[0] if index == 0 else text_frame.add_paragraph()
            paragraph.text = str(paragraph_text)
            paragraph.level = 0
            paragraph.font.size = PptPt(20)

    presentation.save(PPT_PPTX)


if __name__ == "__main__":
    generate_report_docx()
    generate_pptx()
    print(f"Generated: {REPORT_DOCX}")
    print(f"Generated: {PPT_PPTX}")
