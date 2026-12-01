"""Export Naskah_Jurnal_DIFW_KNN.md to publication-formatted manuscript/Manuscript_DIFW_KNN.docx."""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MD_PATH = PROJECT_ROOT / "Naskah_Jurnal_DIFW_KNN.md"
OUT_DIR = PROJECT_ROOT / "manuscript"
DOCX_PATH = OUT_DIR / "Manuscript_DIFW_KNN.docx"


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def add_formatted_runs(paragraph, text: str) -> None:
    """Render basic markdown bold/italic/code spans cleanly into a docx paragraph."""
    # Strip LaTeX math delimiters for clean readable prose in Word
    clean = text.replace("$$", "").replace("$", "")
    clean = clean.replace("\\text{Holm}", "Holm").replace("\\text{FN}", "FN").replace("\\text{FP}", "FP")
    clean = clean.replace("\\mathcal{D}", "D").replace("\\mathcal{L}", "L")
    clean = clean.replace("\\mathcal{N}", "N").replace("\\mathcal{C}", "C")
    clean = clean.replace("\\mathbb{I}", "I").replace("\\Delta", "Delta ")
    clean = clean.replace("\\rho", "rho").replace("\\tau", "tau").replace("\\epsilon", "eps")
    clean = clean.replace("\\lambda", "lambda").replace("\\sum", "sum").replace("\\approx", "~=")
    clean = clean.replace("\\times", "x").replace("\\ge", ">=").replace("\\le", "<=").replace("\\neq", "!=")
    clean = clean.replace("\\in", "in").replace("\\mid", "|").replace("\\hat{P}", "P_hat")
    clean = clean.replace("{,}", ",")

    pattern = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
    pos = 0
    for m in pattern.finditer(clean):
        if m.start() > pos:
            paragraph.add_run(clean[pos : m.start()])
        tok = m.group(0)
        if tok.startswith("**") and tok.endswith("**"):
            r = paragraph.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("*") and tok.endswith("*"):
            r = paragraph.add_run(tok[1:-1])
            r.italic = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = paragraph.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(9.5)
        pos = m.end()
    if pos < len(clean):
        paragraph.add_run(clean[pos:])


def add_markdown_table(doc: Document, table_lines: list[str]) -> None:
    rows = []
    for idx, line in enumerate(table_lines):
        if idx == 1 and set(line.replace("|", "").replace("-", "").replace(":", "").strip()) == set():
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        rows.append(cells)
    if not rows:
        return

    table = doc.add_table(rows=len(rows), cols=len(rows[0]))
    table.style = "Table Grid"
    for r_idx, row_vals in enumerate(rows):
        for c_idx, val in enumerate(row_vals):
            cell = table.cell(r_idx, c_idx)
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            add_formatted_runs(p, val)
            for run in p.runs:
                run.font.size = Pt(8.5)
                if r_idx == 0:
                    run.bold = True
                    run.font.color.rgb = RGBColor(255, 255, 255)
            if r_idx == 0:
                set_cell_shading(cell, "1E3A8A")
            elif r_idx % 2 == 1:
                set_cell_shading(cell, "F8FAFC")
    doc.add_paragraph()


def add_figure_block(doc: Document, img_rel_path: str, caption: str, width_in: float = 5.8) -> None:
    img_path = PROJECT_ROOT / img_rel_path
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p_cap.add_run(caption)
    r.italic = True
    r.font.size = Pt(9.5)


def export_docx() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = Document()

    # Configure page margins and base Normal style
    for sec in doc.sections:
        sec.top_margin = Inches(0.9)
        sec.bottom_margin = Inches(0.9)
        sec.left_margin = Inches(0.9)
        sec.right_margin = Inches(0.9)

    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(5)

    lines = MD_PATH.read_text(encoding="utf-8").splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line or line == "---":
            i += 1
            continue

        # Tables
        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            t_lines = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                t_lines.append(lines[i])
                i += 1
            add_markdown_table(doc, t_lines)
            continue

        # Display math block $$...$$
        if line.startswith("$$") and line.endswith("$$"):
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_formatted_runs(p, line)
            for r in p.runs:
                r.italic = True
            i += 1
            continue

        # Embedded image ![caption](path)
        img_match = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", line)
        if img_match:
            cap = img_match.group(1)
            rel = img_match.group(2)
            # Check if next line is italic caption
            if i + 1 < len(lines) and lines[i + 1].startswith("*") and lines[i + 1].endswith("*"):
                cap = lines[i + 1].strip("*")
                i += 1
            add_figure_block(doc, rel, cap, width_in=4.8)
            i += 1
            continue

        # Headings
        if line.startswith("# "):
            p = doc.add_heading(line[2:].strip(), level=0)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            i += 1
            continue
        if line.startswith("## "):
            doc.add_heading(line[3:].strip(), level=1)
            i += 1
            continue
        if line.startswith("### "):
            doc.add_heading(line[4:].strip(), level=2)
            i += 1
            continue

        # Bullet or numbered list
        if line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            add_formatted_runs(p, line[2:].strip())
            i += 1
            continue

        num_match = re.match(r"^(\d+)\.\s+(.*)$", line)
        if num_match:
            p = doc.add_paragraph(style="List Number")
            add_formatted_runs(p, num_match.group(2).strip())
            i += 1
            continue

        # Regular paragraph
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        add_formatted_runs(p, line)
        i += 1

    # Append key empirical figures at end of Results / Appendix for complete visual manuscript
    doc.add_heading("Lampiran Grafik Utama Hasil Eksperimen", level=1)
    add_figure_block(
        doc,
        "outputs/comparative_ablation/figures/01_ablation_waterfall.png",
        "Gambar 2. Studi ablasi bertahap E0–E5 pada Hold-out Test Set (N = 9.043).",
        width_in=6.2,
    )
    add_figure_block(
        doc,
        "outputs/external_comparators/figures/02_external_comparators_benchmark.png",
        "Gambar 3. Perbandingan DIFW-KNN terhadap lima pembanding eksternal pada split 80:20 identik.",
        width_in=6.2,
    )
    add_figure_block(
        doc,
        "outputs/explainability_lime/figures/01_lime_representative_cases.png",
        "Gambar 4. Penjelasan lokal LIME pada kasus representatif Hold-out Test (TP, FP, FN, TN).",
        width_in=6.0,
    )

    doc.save(str(DOCX_PATH))
    return DOCX_PATH


if __name__ == "__main__":
    out = export_docx()
    print(f"Exported manuscript DOCX: {out} ({out.stat().st_size:,} bytes)")
