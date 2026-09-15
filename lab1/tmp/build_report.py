from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "Лабораторийн ажил 1 тайлан.docx"
FIGURE = ROOT / "output" / "results" / "figures" / "results_overview.png"


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=80, start=100, bottom=80, end=100):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for margin, value in (("top", top), ("start", start), ("bottom", bottom), ("end", end)):
        node = tc_mar.find(qn(f"w:{margin}"))
        if node is None:
            node = OxmlElement(f"w:{margin}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_table_borders(table, color="D9D9D9"):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = borders.find(qn(f"w:{edge}"))
        if tag is None:
            tag = OxmlElement(f"w:{edge}")
            borders.append(tag)
        tag.set(qn("w:val"), "single")
        tag.set(qn("w:sz"), "6")
        tag.set(qn("w:color"), color)


def set_repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    tr_pr.append(repeat)


def keep_with_next(paragraph):
    paragraph.paragraph_format.keep_with_next = True


doc = Document()
section = doc.sections[0]
section.page_width = Inches(8.5)
section.page_height = Inches(11)
section.top_margin = Inches(0.62)
section.bottom_margin = Inches(0.58)
section.left_margin = Inches(0.72)
section.right_margin = Inches(0.72)

styles = doc.styles
normal = styles["Normal"]
normal.font.name = "Arial"
normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
normal.font.size = Pt(10.5)
normal.font.color.rgb = RGBColor(0, 0, 0)
normal.paragraph_format.space_after = Pt(4)
normal.paragraph_format.line_spacing = 1.05

title_style = styles["Title"]
title_style.font.name = "Arial"
title_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
title_style.font.size = Pt(20)
title_style.font.bold = True
title_style.font.color.rgb = RGBColor(0, 0, 0)
title_style.paragraph_format.space_after = Pt(10)
title_ppr = title_style.element.get_or_add_pPr()
title_border = title_ppr.find(qn("w:pBdr"))
if title_border is not None:
    title_ppr.remove(title_border)

for style_name, size in (("Heading 1", 13), ("Heading 2", 11)):
    style = styles[style_name]
    style.font.name = "Arial"
    style._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    style.font.size = Pt(size)
    style.font.bold = True
    style.font.color.rgb = RGBColor(0, 0, 0)
    style.paragraph_format.space_before = Pt(7)
    style.paragraph_format.space_after = Pt(4)
    style.paragraph_format.keep_with_next = True

title = doc.add_paragraph(style="Title")
title.alignment = WD_ALIGN_PARAGRAPH.CENTER
title.add_run("Лабораторийн ажил 1 тайлан")
title_border = title._p.get_or_add_pPr().find(qn("w:pBdr"))
if title_border is not None:
    title._p.get_or_add_pPr().remove(title_border)

subtitle = doc.add_paragraph()
subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
subtitle.paragraph_format.space_after = Pt(10)
r = subtitle.add_run("Дүрсийн файлтай танилцах")
r.bold = True
r.font.size = Pt(12)

meta = doc.add_table(rows=2, cols=2)
meta.autofit = False
meta.columns[0].width = Inches(3.55)
meta.columns[1].width = Inches(3.55)
meta.cell(0, 0).text = "Оюутан: ____________________"
meta.cell(0, 1).text = "Огноо: ____________________"
meta.cell(1, 0).text = "Хичээл: Компьютерын хараа"
meta.cell(1, 1).text = "Орчин: GNU Octave"
for row in meta.rows:
    for cell in row.cells:
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_margins(cell, top=70, bottom=70)
        for p in cell.paragraphs:
            p.paragraph_format.space_after = Pt(0)
set_table_borders(meta)

doc.add_heading("Зорилго", level=1)
p = doc.add_paragraph(
    "Нэг хавтас дахь бүх JPG дүрсийг уншиж ижил хэмжээтэй саарал дүрс болгоод, "
    "нийт дүрсийн дундаж болон дүрс бүрийн дунджаас хазайлтыг файл болгон хадгалах."
)

doc.add_heading("Ашигласан функцууд", level=1)
functions = [
    ("dir, length", "JPG файлуудын жагсаалт ба тоо"),
    ("imread, rgb2gray", "Дүрс унших ба саарал болгох"),
    ("imresize, size", "Дүрсийг 500 × 600 болгох ба хэмжээг шалгах"),
    ("reshape", "Матрицыг вектор болгож буцаан хэлбэржүүлэх"),
    ("min, max", "Хазайлтын утгыг 0–255 завсарт хязгаарлах"),
    ("strcat, num2str", "Гаралтын нэр ба мэдээллийн мөр үүсгэх"),
    ("imwrite", "Үр дүнг JPG файлаар хадгалах"),
]
table = doc.add_table(rows=1, cols=2)
table.autofit = False
table.columns[0].width = Inches(2.0)
table.columns[1].width = Inches(5.1)
headers = table.rows[0].cells
headers[0].text = "Функц"
headers[1].text = "Үүрэг"
set_repeat_table_header(table.rows[0])
for cell in headers:
    set_cell_shading(cell, "1F4E78")
    for run in cell.paragraphs[0].runs:
        run.font.color.rgb = RGBColor(255, 255, 255)
        run.bold = True
for idx, (name, purpose) in enumerate(functions):
    cells = table.add_row().cells
    cells[0].text = name
    cells[1].text = purpose
    if idx % 2:
        for cell in cells:
            set_cell_shading(cell, "EAF2F8")
for row in table.rows:
    for cell in row.cells:
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_margins(cell)
        for p in cell.paragraphs:
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
set_table_borders(table)

doc.add_heading("Кодын ажиллагаа", level=1)
steps = [
    "dir() ашиглан input/faces-orig хавтасны бүх JPG файлыг олно.",
    "Зураг бүрийг саарал болгож 500 × 600 хэмжээ рүү хувирган double төрөлд нэмж дунджийг олно.",
    "Зураг бүрээс дундаж матрицыг хасна. 128 нь тэг хазайлт байхаар утгыг дүрслэх мужид шилжүүлнэ.",
    "mean_img.jpg болон нэр бүрийн *_deviation.jpg файлыг output/results хавтаст хадгална.",
]
for item in steps:
    p = doc.add_paragraph(style="List Number")
    p.paragraph_format.space_after = Pt(2)
    p.add_run(item)

doc.add_page_break()
doc.add_heading("Үр дүн", level=1)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.keep_with_next = True
p.add_run().add_picture(str(FIGURE), width=Inches(7.0))
caption = doc.add_paragraph("Зураг 1. Дундаж дүрс болон сонгосон хазайлтын дүрсүүд")
caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
caption.paragraph_format.space_after = Pt(7)
for run in caption.runs:
    run.italic = True
    run.font.size = Pt(9)

summary = doc.add_table(rows=1, cols=2)
summary.autofit = False
summary.columns[0].width = Inches(4.9)
summary.columns[1].width = Inches(2.2)
summary.rows[0].cells[0].text = "Шалгалт"
summary.rows[0].cells[1].text = "Үр дүн"
for cell in summary.rows[0].cells:
    set_cell_shading(cell, "1F4E78")
    for run in cell.paragraphs[0].runs:
        run.font.color.rgb = RGBColor(255, 255, 255)
        run.bold = True
for idx, (label, value) in enumerate([
    ("Уншсан эх дүрс", "700"),
    ("Дундаж дүрс", "1"),
    ("Хазайлтын дүрс", "700"),
    ("Гаралтын хэмжээ", "500 × 600 px"),
    ("Ажиллагааны төлөв", "Алдаагүй"),
]):
    cells = summary.add_row().cells
    cells[0].text = label
    cells[1].text = value
    if idx % 2:
        for cell in cells:
            set_cell_shading(cell, "EAF2F8")
for row in summary.rows:
    for j, cell in enumerate(row.cells):
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        set_cell_margins(cell)
        for p in cell.paragraphs:
            p.paragraph_format.space_after = Pt(0)
            if j == 1:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
set_table_borders(summary)

doc.add_heading("Дүгнэлт", level=1)
doc.add_paragraph(
    "main.m код 700 дүрсийг бүрэн боловсруулж, нийтлэг нүүрний бүдэг бүтэцтэй дундаж дүрс "
    "болон дүрс тус бүрийн ялгааг харуулах 700 хазайлтын дүрс үүсгэлээ. "
    "Сөрөг ба эерэг ялгааг алдахгүй харагдуулахын тулд тэг хазайлтыг саарал 128 утгаар дүрслэв."
)
p = doc.add_paragraph()
p.add_run("Хавсаргасан код: ").bold = True
p.add_run("main.m")

for section in doc.sections:
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = footer.add_run("Лабораторийн ажил 1")
    run.font.name = "Arial"
    run.font.size = Pt(8)
    run.font.color.rgb = RGBColor(100, 100, 100)

OUT.parent.mkdir(parents=True, exist_ok=True)
doc.save(OUT)
print(OUT)
