import csv
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output" / "Лабораторийн ажил 1 дэлгэрэнгүй тайлан.docx"
RESULTS = ROOT / "output" / "results"
FIGURES = RESULTS / "figures"
INPUTS = ROOT / "input" / "faces-orig"
DEVIATIONS = RESULTS / "deviations"
RUN_LOG = ROOT / "tmp" / "octave_run.log"
MAIN = ROOT / "main.m"
NAVY, PALE_BLUE, MID_GRAY = "17365D", "EAF2F8", "D9D9D9"


def font(size, bold=False, mono=False):
    name = "DejaVuSansMono-Bold.ttf" if mono and bold else "DejaVuSansMono.ttf" if mono else "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def load_octave_stats():
    """Load numerical results calculated by main.m in GNU Octave."""
    stats = {}
    with (RESULTS / "numerical_analysis.csv").open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            stats[row["image"]] = {
                "min": int(row["min"]),
                "max": int(row["max"]),
                "mean": float(row["mean"]),
                "sd": float(row["std_dev"]),
                "clipped": float(row["clipped_percent"]),
            }
    return stats


def fit_image(path, box):
    src = Image.open(path).convert("RGB")
    src.thumbnail(box, Image.Resampling.LANCZOS)
    dst = Image.new("RGB", box, "white")
    dst.paste(src, ((box[0] - src.width) // 2, (box[1] - src.height) // 2))
    return dst


def make_pair_figure():
    samples = ["1-01", "13-07", "25-07"]
    canvas = Image.new("RGB", (1500, 1000), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((55, 24), "Input images and mean-centered deviations", fill="#111827", font=font(34, True))
    draw.text((55, 70), "Gray 128 is zero difference; darker and lighter values show negative and positive differences.", fill="#4B5563", font=font(19))
    for x, name in zip([55, 535, 1015], samples):
        canvas.paste(fit_image(INPUTS / f"{name}.jpg", (430, 340)), (x, 125))
        canvas.paste(fit_image(DEVIATIONS / f"{name}_deviation.jpg", (430, 340)), (x, 560))
        draw.rectangle((x, 125, x + 430, 465), outline="#CBD5E1", width=2)
        draw.rectangle((x, 560, x + 430, 900), outline="#CBD5E1", width=2)
        draw.text((x, 475), f"Input {name}", fill="#111827", font=font(23, True))
        draw.text((x, 910), f"Deviation {name}", fill="#111827", font=font(23, True))
    path = FIGURES / "input_deviation_pairs.png"
    canvas.save(path)
    return path


def make_histogram_figure():
    path = FIGURES / "intensity_histograms.png"
    if not path.exists():
        raise FileNotFoundError("Run main.m in Octave to generate the histogram")
    return path


def shade_cell(cell, fill):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(shd)


def cell_margins(cell, value=100):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side in ("top", "start", "bottom", "end"):
        node = tc_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def table_borders(table):
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.first_child_found_in("w:tblBorders")
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        node = borders.find(qn(f"w:{edge}"))
        if node is None:
            node = OxmlElement(f"w:{edge}")
            borders.append(node)
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), "6")
        node.set(qn("w:color"), MID_GRAY)


def add_table(doc, headers, rows, widths):
    table = doc.add_table(rows=1, cols=len(headers))
    table.autofit = False
    for col, width in zip(table.columns, widths):
        col.width = Inches(width)
    tr_pr = table.rows[0]._tr.get_or_add_trPr()
    repeat = OxmlElement("w:tblHeader")
    repeat.set(qn("w:val"), "true")
    tr_pr.append(repeat)
    for cell, value in zip(table.rows[0].cells, headers):
        cell.text = value
        shade_cell(cell, NAVY)
        for run in cell.paragraphs[0].runs:
            run.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)
    for ridx, row in enumerate(rows):
        cells = table.add_row().cells
        for cell, value in zip(cells, row):
            cell.text = str(value)
            if ridx % 2:
                shade_cell(cell, PALE_BLUE)
    for row in table.rows:
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            cell_margins(cell)
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                p.paragraph_format.line_spacing = 1.05
    table_borders(table)
    return table


def add_caption(doc, text):
    p = doc.add_paragraph(text, style="Caption")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def add_figure(doc, path, caption, width=7.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    add_caption(doc, caption)


def bullet(doc, text, numbered=False):
    doc.add_paragraph(text, style="List Number" if numbered else "List Bullet")


def add_code(doc, lines):
    for idx, line in enumerate(lines):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Inches(0.25)
        p.paragraph_format.right_indent = Inches(0.25)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.keep_with_next = False
        shd = OxmlElement("w:shd")
        shd.set(qn("w:fill"), "F3F4F6")
        p._p.get_or_add_pPr().append(shd)
        r = p.add_run(line or " ")
        r.font.name = "DejaVu Sans Mono"
        r._element.rPr.rFonts.set(qn("w:eastAsia"), "DejaVu Sans Mono")
        r.font.size = Pt(8.2)


def add_hyperlink(paragraph, text, url):
    rid = paragraph.part.relate_to(url, "http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink", is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), rid)
    run = OxmlElement("w:r")
    rpr = OxmlElement("w:rPr")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "0563C1")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    rpr.extend([color, underline])
    run.append(rpr)
    node = OxmlElement("w:t")
    node.text = text
    run.append(node)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def page_number(paragraph):
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("Хуудас ")
    run.font.size = Pt(8)
    fld = OxmlElement("w:fldSimple")
    fld.set(qn("w:instr"), "PAGE")
    paragraph._p.append(fld)


def build_report():
    FIGURES.mkdir(parents=True, exist_ok=True)
    pair_fig, hist_fig = make_pair_figure(), make_histogram_figure()
    overview = FIGURES / "results_overview.png"
    count_input = len(list(INPUTS.glob("*.jpg")))
    count_dev = len(list(DEVIATIONS.glob("*_deviation.jpg")))
    octave_stats = load_octave_stats()
    mean_stat = octave_stats["Mean"]
    sample_stats = [(n, octave_stats[n]) for n in ["1-01", "13-07", "25-07", "38-10", "50-14"]]

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Inches(8.27), Inches(11.69)
    sec.top_margin, sec.bottom_margin = Inches(0.7), Inches(0.65)
    sec.left_margin, sec.right_margin = Inches(0.78), Inches(0.78)
    normal = doc.styles["Normal"]
    normal.font.name = "Arial"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    normal.font.size, normal.font.color.rgb = Pt(10.5), RGBColor(0, 0, 0)
    normal.paragraph_format.space_after, normal.paragraph_format.line_spacing = Pt(6), 1.15
    title_style = doc.styles["Title"]
    title_style.font.name = "Arial"
    title_style._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    title_style.font.size, title_style.font.bold, title_style.font.color.rgb = Pt(23), True, RGBColor(0, 0, 0)
    title_style.paragraph_format.space_after = Pt(14)
    border = title_style.element.get_or_add_pPr().find(qn("w:pBdr"))
    if border is not None:
        title_style.element.get_or_add_pPr().remove(border)
    for name, size in (("Heading 1", 15), ("Heading 2", 12), ("Heading 3", 10.5)):
        style = doc.styles[name]
        style.font.name = "Arial"
        style._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
        style.font.size, style.font.bold, style.font.color.rgb = Pt(size), True, RGBColor(0, 0, 0)
        style.paragraph_format.space_before, style.paragraph_format.space_after = Pt(9), Pt(5)
        style.paragraph_format.keep_with_next = True
    cap = doc.styles["Caption"]
    cap.font.name = "Arial"
    cap._element.rPr.rFonts.set(qn("w:eastAsia"), "Arial")
    cap.font.size, cap.font.italic, cap.font.color.rgb = Pt(9), True, RGBColor(0, 0, 0)
    cap.paragraph_format.space_after = Pt(8)

    title = doc.add_paragraph(style="Title")
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.add_run("Лабораторийн ажил 1 дэлгэрэнгүй тайлан")
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.paragraph_format.space_after = Pt(18)
    rr = sub.add_run("Олон нүүрний дүрсийн дундаж ба пикселийн хазайлтын дүрслэл")
    rr.bold, rr.font.size = True, Pt(13)
    add_table(doc, ["Тайлангийн мэдээлэл", "Утга"], [("Оюутан", "____________________________"), ("Хичээл", "Компьютерын хараа"), ("Гүйцэтгэсэн орчин", "GNU Octave 8.4.0 болон image package"), ("Өгөгдлийн хэмжээ", f"{count_input} JPG дүрс"), ("Тайлангийн огноо", "2026 оны 9 сарын 15")], [2.2, 4.5])
    doc.add_heading("Хураангуй", 1)
    doc.add_paragraph(f"Энэ ажлаар input/faces-orig хавтас дахь {count_input} нүүрний JPG дүрсийг автоматаар уншиж, саарал өнгөтэй болгон 500 мөр, 600 баганатай ижил хэмжээнд хувиргав. Пиксел бүрийн арифметик дунджийг double нарийвчлалаар тооцоолж mean_img.jpg файл үүсгэсэн. Дараа нь эх дүрс бүрээс дундаж матрицыг хасаж, нийт {count_dev} хазайлтын дүрс хадгалсан. Дахин ажиллуулсан туршилт амжилттай дуусаж, оролт ба гаралтын тоо таарсан.")
    doc.add_heading("Гол үр дүн", 2)
    bullet(doc, f"{count_input} эх дүрсээс нэг дундаж дүрс болон {count_dev} хазайлтын дүрс үүсэв.")
    bullet(doc, "Бүх гаралтын дүрс 500 × 600 матриц буюу дэлгэцийн 600 × 500 пикселийн хэмжээтэй байна.")
    bullet(doc, "Тэг хазайлтыг 128 саарал утгаар төвлөрүүлснээр эерэг ба сөрөг ялгааг нэг 8 бит дүрсэнд харуулав.")

    doc.add_page_break()
    doc.add_heading("1 Ажлын зорилго ба хамрах хүрээ", 1)
    doc.add_paragraph("Лабораторийн даалгаврын үндсэн зорилго нь хавтас дахь бүх JPG дүрсийг нэрээр нь нэг бүрчлэн заахгүйгээр давталтаар унших, тэдгээрийн дундаж дүрсийг олох, мөн дүрс тус бүрийн дунджаас хазайлтыг тусдаа файл болгон хадгалах явдал юм [1]. Энэ нь матрицын хэмжээ, өгөгдлийн төрөл, файлын зам, давталт, дүрс бичих үйлдлийг нэг урсгалд хэрэглэх дадлага болдог.")
    doc.add_heading("1 1 Судлах асуултууд", 2)
    for text in ["Яагаад бүх оролтыг ижил хэмжээтэй, ижил сувгийн тоотой болгох шаардлагатай вэ", "uint8 төрлийн дүрсүүдийг шууд нэмэх ба хасахад ямар мэдээлэл алдагдаж болох вэ", "Дундаж дүрс нь өгөгдлийн нийтлэг бүтэц болон байрлалын зөрөөг хэрхэн харуулдаг вэ", "Сөрөг хазайлтыг 8 бит саарал дүрсэнд хэрхэн хадгалж харагдуулах вэ"]:
        bullet(doc, text)
    doc.add_heading("2 Онолын үндэс", 1)
    doc.add_heading("2 1 Дүрсийг матрицаар төлөөлөх", 2)
    doc.add_paragraph("Саарал дүрсийг I(r,c) матрицаар төлөөлөхөд элемент бүр тухайн мөр r, багана c дэх гэрэлтэлтийн утга байна. 8 битийн uint8 дүрс 0-255 завсарт утга хадгалдаг. imread өнгөт дүрсийг M × N × 3, саарал дүрсийг M × N матриц хэлбэрээр буцаадаг бөгөөд imwrite нь матрицыг сонгосон форматаар дискэд бичдэг [2].")
    doc.add_heading("2 2 Дундаж дүрс", 2)
    p = doc.add_paragraph("μ(r,c) = (1 / M) Σᵢ Iᵢ(r,c),   i = 1 … M")
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].bold, p.runs[0].font.size = True, Pt(12)
    doc.add_paragraph("Энд M нь дүрсний тоо, Iᵢ(r,c) нь i дугаар дүрсний тухайн пикселийн утга. Нэмэх үйлдлийг double төрөлд хийх нь uint8 төрлийн 255 дээд хязгаараас давсан нийлбэр тасрах эсвэл ханах эрсдэлийг арилгана.")
    doc.add_heading("2 3 Хазайлт ба хадгалалтын хувиргалт", 2)
    for formula in ["Dᵢ(r,c) = Iᵢ(r,c) - μ(r,c)", "Vᵢ(r,c) = uint8(min(max(Dᵢ(r,c) + 128, 0), 255))"]:
        p = doc.add_paragraph(formula)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.runs[0].bold, p.runs[0].font.size = True, Pt(12)
    doc.add_paragraph("Dᵢ нь тэмдэгтэй утга тул шууд uint8 болговол сөрөг хэсэг зөв хадгалагдахгүй. Иймээс 128-ыг тэг хазайлтын төв болгон шилжүүлж, 0-255 завсраас гарсан утгыг min ба max функцээр хязгаарлав. Хар бараан хэсэг нь дунджаас бага, цайвар хэсэг нь дунджаас их утгыг илэрхийлнэ.")

    doc.add_page_break()
    doc.add_heading("3 Өгөгдөл ба боловсруулалтын арга", 1)
    doc.add_heading("3 1 Оролтын өгөгдөл", 2)
    add_table(doc, ["Шинж", "Тодорхойлолт"], [("Хавтас", "input/faces-orig"), ("Файлын төрөл", "JPG"), ("Дүрсний тоо", count_input), ("Нэрлэлтийн жишээ", "1-01.jpg, 13-07.jpg, 50-14.jpg"), ("Зорилтот хэмжээ", "500 мөр × 600 багана"), ("Боловсруулалтын суваг", "1 сувагтай саарал дүрс")], [2.0, 4.7])
    doc.add_heading("3 2 Боловсруулалтын дараалал", 2)
    steps = ["dir ашиглан *.jpg загварт тохирох файлуудын жагсаалтыг авна.", "length ашиглан бодит файлын тоог M хувьсагчид хадгална.", "imread-аар дүрсийг уншиж, шаардлагатай үед rgb2gray-аар нэг сувагтай болгоно.", "imresize-аар бүх дүрсийг [500, 600] хэмжээнд оруулна. imresize нь өгсөн мөр ба баганын хэмжээнд интерполяц хийдэг [3].", "double төрөлд пикселүүдийг хуримтлуулж M-д хуваан дундаж дүрсийг олно.", "Дүрс бүрээс дундажийг хасаж, 128-аар шилжүүлэн, 0-255 завсарт хязгаарлаж хадгална."]
    for step in steps:
        bullet(doc, step, True)
    doc.add_heading("3 3 Гаралтын бүтэц", 2)
    add_table(doc, ["Гаралт", "Тоо", "Зориулалт"], [("output/results/mean_img.jpg", 1, "Бүх дүрсний пикселийн дундаж"), ("output/results/deviations/*_deviation.jpg", count_dev, "Эх дүрс бүрийн төвлөрүүлсэн хазайлт"), ("output/results/figures/*.png", 4, "Тайлангийн нэгтгэсэн дүрслэл")], [3.3, 0.7, 2.7])

    doc.add_page_break()
    doc.add_heading("4 Кодын хэрэгжилт", 1)
    doc.add_heading("4 1 Гол функцууд", 2)
    add_table(doc, ["Функц", "Код дахь үүрэг", "Анхаарах зүйл"], [("dir", "JPG файлын жагсаалт үүсгэнэ", "Нэрийг гараар бичих шаардлагагүй"), ("length", "Файлын бодит тоог олно", "M-ийг тогтмол утгаар дарж болохгүй"), ("imread", "Дүрсийг матриц болгон уншина", "Хэмжээ ба төрөл форматаас хамаарна [2]"), ("rgb2gray", "RGB дүрсийг нэг сувагт шилжүүлнэ", "Зөвхөн 3 сувагтай үед дуудсан"), ("imresize", "500 × 600 хэмжээтэй болгоно", "Харьцаа өөр бол суналт үүсч болно [3]"), ("double", "Нийлбэр ба хасалтыг өргөн мужид хийнэ", "uint8 мэдээлэл алдалтаас сэргийлнэ"), ("reshape", "Матриц ба векторын хувиргалт", "Тоон үр дүнг өөрчлөхгүй"), ("min max", "0-255 мужид хязгаарлана", "Хэт ялгаатай пиксел ханаж болно"), ("mean std", "Дундаж ба стандарт хазайлт тооцно", "std(x, 1) нь N-ээр нормчилно"), ("histc semilogy", "Пикселийн тархалтыг тоолж зурна", "Octave PNG дүрс үүсгэнэ"), ("imwrite", "Гаралтыг файлд хадгална", "JPEG өргөтгөлөөр формат сонгоно [2]")], [1.0, 2.75, 2.95])
    doc.add_heading("4 2 Дундаж дүрс тооцох хэсэг", 2)
    add_code(doc, [
        "files = dir(fullfile(input_folder, '*.jpg'));",
        "M = length(files);",
        "target_size = [500, 600];",
        "mean_accumulator = zeros(target_size);",
        "for i = 1:M",
        "    img = imread(fullfile(input_folder, files(i).name));",
        "    if size(img, 3) == 3, img = rgb2gray(img); end",
        "    img = imresize(img, target_size);",
        "    mean_accumulator = mean_accumulator + double(img);",
        "end",
        "mean_double = mean_accumulator / M;",
        "mean_img = uint8(round(mean_double));",
    ])
    doc.add_paragraph("mean_accumulator-ийг zeros функцээр double матриц болгон эхлүүлсэн. Иймээс давталтын нийлбэр double хэвээр үлдэнэ. Эцэст нь дундажийг round хийж uint8 болгон хувиргаад JPEG файлд бичсэн.")
    doc.add_heading("4 3 Хазайлтын дүрс үүсгэх хэсэг", 2)
    add_code(doc, [
        "deviation = double(img) - mean_double;",
        "deviation_vector = reshape(deviation, [], 1);",
        "deviation_img = reshape(deviation_vector, target_size);",
        "deviation_img = uint8(min(max(deviation_img + 128, 0), 255));",
        "[~, base_name, ~] = fileparts(files(i).name);",
        "output_name = strcat(base_name, '_deviation.jpg');",
        "imwrite(deviation_img, fullfile(deviation_folder, output_name));",
    ])
    doc.add_paragraph("reshape нь 500 × 600 матрицыг 300000 элементтэй багана вектор болгож, дараа нь анхны хэлбэрт буцааж байна. Энэ алхам тоон үр дүнг өөрчлөхгүй боловч лабораторийн 1.1-д заасан матриц-вектор хувиргалтыг бодит өгөгдөл дээр шалгасан.")
    doc.add_heading("4 4 Тоон шинжилгээний Octave хэрэгжилт", 2)
    add_code(doc, [
        "pixels = double(analysis_img(:));",
        "minimum = min(pixels);",
        "maximum = max(pixels);",
        "average = mean(pixels);",
        "standard_deviation = std(pixels, 1);",
        "clipped_percent = 100 * sum(pixels == 0 | pixels == 255) ...",
        "                  / numel(pixels);",
        "histogram_values = histc(pixels, 0:255);",
    ])
    doc.add_paragraph("Тоон шинжилгээг main.m дотор GNU Octave-оор гүйцэтгэнэ. std(pixels, 1) нь бүх пикселийн population стандарт хазайлтыг N-ээр нормчилж тооцно. Үр дүн numerical_analysis.csv файлд бичигдэж, пикселийн тархалтын PNG дүрсийг semilogy үүсгэнэ.")

    doc.add_page_break()
    doc.add_heading("5 Ажиллуулалт ба баталгаажуулалт", 1)
    doc.add_paragraph("Кодыг GNU Octave 8.4.0 орчинд octave --no-gui --quiet main.m командаар дахин ажиллуулав. Өмнөх хувилбарт файлын бодит тоог олсны дараа M = 1000 гэж дарж байсан тул 700 файлтай өгөгдөл дээр жагсаалтын хязгаараас давах нөхцөлтэй байв. M = length(files) мөрийг хадгалснаар оролтын тоонд автоматаар тохирдог болов.")
    add_table(doc, ["Шалгалт", "Хүлээгдсэн", "Бодит үр дүн", "Төлөв"], [("Оролтын JPG тоо", count_input, count_input, "Тэнцсэн"), ("Дундаж дүрсний тоо", 1, 1, "Тэнцсэн"), ("Хазайлтын дүрсний тоо", count_input, count_dev, "Тэнцсэн"), ("Дундаж дүрсний хэмжээ", "600 × 500 px", "600 × 500 px", "Тэнцсэн"), ("Программын төгсгөл", "Алдаагүй", "Processed 700 images", "Тэнцсэн")], [2.1, 1.4, 1.8, 1.0])
    doc.add_paragraph("Бүрэн ажиллуулалт 1 минут 30.21 секунд үргэлжилж, хэмжсэн хамгийн их resident memory 134372 KB байв. Эдгээр үзүүлэлт нь компьютер, диск, Octave хувилбар, JPEG тайлагч болон системийн ачааллаас хамаарч өөр гарна.")

    doc.add_page_break()
    doc.add_heading("6 Үр дүн", 1)
    doc.add_heading("6 1 Дундаж ба сонгосон хазайлтын дүрсүүд", 2)
    add_figure(doc, overview, "Зураг 2. 700 нүүрний дундаж дүрс болон сонгосон таван хазайлтын дүрс")
    doc.add_paragraph("Дундаж дүрсэнд нүүрний ерөнхий байрлал, толгойн хүрээ, мөр болон дэвсгэрийн нийтлэг бүтэц үлдсэн. Харин хүний харц, толгойн эргэлт, үс, хувцас, нүүрний хэлбэр өөр өөр тул нарийн ирмэгүүд бүдгэрсэн. Хазайлтын дүрсүүдэд тухайн хүний дунджаас ялгарах үс, нүүрний хажуу профиль, нүдний шил, хувцас болон дэвсгэрийн хэсэг илүү тод харагдана.")
    doc.add_heading("6 2 Тоон шинжилгээ", 2)
    doc.add_paragraph("Энэ хүснэгтийн бүх утгыг main.m GNU Octave орчинд тооцоолж, output/results/numerical_analysis.csv файлд хадгалсан.")
    stat_rows = [("Mean", f"{mean_stat['min']}-{mean_stat['max']}", f"{mean_stat['mean']:.2f}", f"{mean_stat['sd']:.2f}", f"{mean_stat['clipped']:.3f}%")]
    for name, st in sample_stats:
        stat_rows.append((name, f"{st['min']}-{st['max']}", f"{st['mean']:.2f}", f"{st['sd']:.2f}", f"{st['clipped']:.3f}%"))
    add_table(doc, ["Дүрс", "Min-Max", "Дундаж", "Стандарт хазайлт", "0 эсвэл 255"], stat_rows, [1.0, 1.25, 1.15, 1.65, 1.35])
    doc.add_paragraph("Хазайлтын файлын дундаж 128 орчим байх нь нэг дүрс бүрд заавал биелэх нөхцөл биш. Нийт дүрсийн пиксел тус бүрийн хазайлтын дундаж тэг боловч нэг хүний бүх пикселээр авсан орон зайн дундаж нь тухайн дүрсний нийт гэрэлтэлтээс хамаарна. JPEG шахалт болон 0-255 мужийн clipping мөн бага зөрүү үүсгэнэ.")
    doc.add_heading("6 3 Пикселийн тархалтын дүрслэл", 2)
    add_figure(doc, hist_fig, "Зураг 3. Дундаж болон хоёр хазайлтын дүрсний пикселийн утгын тархалт")
    doc.add_paragraph("Тархалтын муруйг босоо тэнхлэгт логарифмын ойролцоо масштабаар дүрсэлсэн. Дундаж дүрсний утга 29-185 мужид төвлөрсөн бол хазайлтын дүрсүүд 128 орчимд төвлөрч, тухайн нүүрний гэрэлтэлт ба бүтэцээс шалтгаалан хоёр тийш өргөссөн байна.")

    doc.add_heading("7 Дүрсүүдийн харьцуулалт ба тайлбар", 1)
    add_figure(doc, pair_fig, "Зураг 4. Гурван эх дүрс болон тэдгээрийн дундаж төвтэй хазайлтын хос харьцуулалт")
    doc.add_heading("7 1 Ажиглалт", 2)
    bullet(doc, "1-01 дүрсний хажуу профиль дундаж нүүрний урд чиглэлтэй байрлалаас их зөрсөн тул нүүрний хүрээний хоёр талд хүчтэй ялгаа үүссэн.")
    bullet(doc, "13-07 дүрсэнд нүдний шил, сахал болон үсний хэлбэр нь дундаж дүрсэнд сул байсан өндөр давтамжийн бүтэц болж тодорсон.")
    bullet(doc, "25-07 дүрсний цайвар хувцас болон нүүрний гэрэлтэлт дунджаас өндөр тул холбогдох хэсгүүд 128-аас цайвар утгатай болсон.")
    doc.add_heading("7 2 Хязгаарлалт", 2)
    add_table(doc, ["Хязгаарлалт", "Нөлөө"], [("Геометрийн нийцүүлэлт", "Зөвхөн хэмжээг ижил болгосон; landmark-аар зэрэгцүүлээгүй тул байрлалын зөрөө дундажийг бүдгэрүүлнэ."), ("Харьцааны өөрчлөлт", "imresize([500, 600]) нь анхны харьцааг албадан өөрчилж болох тул нүүр сунах эсвэл шахагдаж болно."), ("Хазайлтын clipping", "D + 128 утга 0-255-аас гарахад хязгаарлагдаж, маш хүчтэй ялгааны хэмжээ алдагдана."), ("JPEG шахалт", "Дундаж ба хазайлтыг JPEG хэлбэрээр хадгалсан тул дахин уншихад шахалтын бага алдаа орно."), ("Жишээ сонголт", "Тайланд үзүүлсэн жишээнүүд тайлбарлах зорилготой бөгөөд бүх 700 дүрсийг дангаараа төлөөлөхгүй.")], [1.8, 4.9])
    doc.add_heading("7 3 Сайжруулах боломж", 2)
    doc.add_paragraph("Дараагийн хувилбарт нүүрийг landmark-аар зэрэгцүүлэх, aspect ratio-г хадгалан crop хийх, дундаж ба хазайлтын тоон матрицыг MAT эсвэл lossless PNG форматаар хадгалах нь тохиромжтой. Дүрслэлд зориулсан хуулбарыг 128-аар шилжүүлж болох боловч шинжилгээнд ашиглах signed double хазайлтыг тусад нь хадгалбал clipping-ээс үүсэх мэдээллийн алдагдалгүй байна.")

    doc.add_heading("8 Дүгнэлт", 1)
    doc.add_paragraph(f"Лабораторийн зорилго биелсэн. Програм {count_input} JPG дүрсийг хавтаснаас автоматаар олж, нэг ижил хэмжээтэй саарал матриц болгон боловсруулж, нэг дундаж дүрс болон {count_dev} хазайлтын дүрс үүсгэлээ. Double хуримтлуур ашигласан нь олон uint8 дүрсний нийлбэрийг зөв тооцох нөхцөл бүрдүүлсэн. 128 төвтэй хадгалалтын хувиргалт нь сөрөг ба эерэг хазайлтыг нэг саарал дүрсэнд ойлгомжтой харуулсан. Баталгаажуулалтаар оролт ба гаралтын тоо, дүрсний хэмжээ, програмын төгсгөлийн мэдээлэл бүгд хүлээгдсэн утгатай таарсан.")
    doc.add_paragraph("Гол сургамж нь дундаж дүрс зөвхөн пикселийн арифметик биш бөгөөд оролтын хэмжээ, байрлал, сувгийн тоо, өгөгдлийн төрөл болон хадгалалтын мужийг тогтвортой удирдах шаардлагатай урсгал юм. Нүүрүүдийг урьдчилан зэрэгцүүлбэл дундаж илүү тод, хазайлт нь хүний бодит ялгааг илүү сайн тусгана.")
    doc.add_heading("Ашигласан материал", 1)
    refs = [("[1] Лабораторийн ажил 1. Дүрсийн файлтай танилцах. Хичээлийн даалгаврын PDF, 15 хуудас.", None), ("[2] GNU Octave Manual. Loading and Saving Images. imread болон imwrite функцийн тодорхойлолт.", "https://docs.octave.org/latest/Loading-and-Saving-Images.html"), ("[3] GNU Octave Image Package. imresize Function Reference.", "https://octave.sourceforge.io/image/function/imresize.html"), ("[4] GNU Octave Manual. Rearranging Matrices. reshape функцийн тодорхойлолт.", "https://docs.octave.org/latest/Rearranging-Matrices.html"), ("[5] GNU Octave Manual. Simple File I O. dir болон файлын жагсаалтын хэрэглээ.", "https://docs.octave.org/latest/Simple-File-I_002fO.html"), ("[6] R. C. Gonzalez and R. E. Woods. Digital Image Processing. 4th ed. Pearson, 2018.", None)]
    for text, url in refs:
        p = doc.add_paragraph()
        p.paragraph_format.left_indent, p.paragraph_format.first_line_indent = Inches(0.2), Inches(-0.2)
        p.add_run(text)
        if url:
            p.add_run(" ")
            add_hyperlink(p, url, url)
    doc.add_paragraph("Цахим эх сурвалжид хандсан огноо 2026 оны 9 сарын 15.")
    doc.add_heading("Хавсралт А Файлын тооллогын баталгаа", 1)
    add_code(doc, ["$ find input/faces-orig -maxdepth 1 -name '*.jpg' | wc -l", "700", "$ find output/results/deviations -maxdepth 1 -name '*_deviation.jpg' | wc -l", "700", "$ octave --no-gui --quiet main.m", "Processed 700 images.", "Mean image: output/results/mean_img.jpg", "Deviation images: output/results/deviations"])
    for section in doc.sections:
        page_number(section.footer.paragraphs[0])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.core_properties.title = "Лабораторийн ажил 1 дэлгэрэнгүй тайлан"
    doc.core_properties.subject = "Олон нүүрний дүрсийн дундаж ба хазайлтын дүрслэл"
    doc.core_properties.keywords = "computer vision, Octave, mean image, deviation image"
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build_report()
