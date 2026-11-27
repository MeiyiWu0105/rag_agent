# -*- coding: utf-8 -*-
"""
将 RAG系统部署与使用文档.md 渲染为 Word (.docx)
纯 Python 标准库实现（zipfile 构造 OOXML），无需 python-docx / pandoc。
"""
import re
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

MD_PATH = Path(__file__).parent / "RAG系统部署与使用文档.md"
DOCX_PATH = Path(__file__).parent / "RAG系统部署与使用文档.docx"

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
CT = "http://schemas.openxmlformats.org/package/2006/content-types"
PR = "http://schemas.openxmlformats.org/package/2006/relationships"

_INLINE = re.compile(r"(\*\*.+?\*\*|`[^`]+`|\[[^\]]+\]\([^)]*\))")
TEXT_ACC = []  # 收集全部可见文本供校验

def esc(s):
    return escape(s, {"\n": "<w:br/>"})

def run_xml(text, bold=False, italic=False, mono=False, size=None,
            color=None, east="宋体"):
    if not text:
        return ""
    props = []
    fonts = '<w:rFonts w:ascii="%s" w:hAnsi="%s" w:eastAsia="%s"/>' % (
        "Consolas" if mono else "Calibri",
        "Consolas" if mono else "Calibri",
        east,
    )
    props.append(fonts)
    if bold:
        props.append("<w:b/>")
    if italic:
        props.append("<w:i/>")
    if color:
        props.append('<w:color w:val="%s"/>' % color)
    if size:
        props.append('<w:sz w:val="%d"/>' % size)
        props.append('<w:szCs w:val="%d"/>' % size)
    TEXT_ACC.append(re.sub(r"<[^>]+>", "", text))
    return "<w:r><w:rPr>%s</w:rPr><w:t xml:space=\"preserve\">%s</w:t></w:r>" % (
        "".join(props), esc(text))

def inline_runs(text, bold=False, italic=False, color=None):
    """把含 **粗体** / `代码` / [链接](url) 的文本拆为多个 run。"""
    out = []
    for part in _INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            out.append(run_xml(part[2:-2], bold=True, italic=italic, color=color))
        elif part.startswith("`") and part.endswith("`"):
            out.append(run_xml(part[1:-1], bold=bold, italic=italic,
                               mono=True, color="1F497D"))
        elif part.startswith("[") and "](" in part:
            out.append(run_xml(part.split("](", 1)[0][1:], bold=bold,
                               italic=italic, color=color))
        else:
            out.append(run_xml(part, bold=bold, italic=italic, color=color))
    return "".join(out)

def para(runs="", style=None, indent=None, space_after=None):
    ppr = []
    if style:
        ppr.append('<w:pStyle w:val="%s"/>' % style)
    if indent:
        ppr.append('<w:ind w:left="%d"/>' % indent)
    if space_after:
        ppr.append('<w:spacing w:after="%d"/>' % space_after)
    return "<w:p>%s%s</w:p>" % (
        ("<w:pPr>%s</w:pPr>" % "".join(ppr)) if ppr else "", runs)

def heading(level, text):
    TEXT_ACC.append(text)
    return '<w:p><w:pPr><w:pStyle w:val="Heading%d"/></w:pPr><w:r><w:t xml:space="preserve">%s</w:t></w:r></w:p>' % (
        level, esc(text))

def quote(text):
    return para(inline_runs(text, italic=True, color="595959"), indent=430)

def bullet(text, num=None):
    prefix = ("%s. " % num) if num is not None else "\u2022  "
    return para(prefix + inline_runs(text), indent=430)

def code_block(lines):
    runs = []
    for j, ln in enumerate(lines):
        if j > 0:
            runs.append("<w:r><w:br/></w:r>")
        runs.append(run_xml(ln, mono=True, size=19, east="宋体"))
    return para("".join(runs), indent=360)

def table_xml(rows):
    ncol = max(len(r) for r in rows)
    borders = "".join(
        '<w:%s w:val="single" w:sz="4" w:space="0" w:color="BFBFBF"/>' % s
        for s in ("top", "left", "bottom", "right", "insideH", "insideV")
    )
    grid = "".join('<w:gridCol w:w="%d"/>' % (9000 // ncol) for _ in range(ncol))
    body = []
    for ri, row in enumerate(rows):
        cells = []
        for ci in range(ncol):
            txt = row[ci] if ci < len(row) else ""
            tcpr = '<w:tcPr><w:tcW w:w="%d" w:type="dxa"/></w:tcPr>' % (9000 // ncol)
            ppr = ""
            if ri == 0:
                ppr = '<w:pPr><w:spacing w:before="40" w:after="40"/></w:pPr>'
            else:
                ppr = '<w:pPr><w:spacing w:before="20" w:after="20"/></w:pPr>'
            cells.append("<w:tc>%s<w:p>%s%s</w:p></w:tc>" % (
                tcpr, ppr, inline_runs(txt, bold=(ri == 0))))
        body.append("<w:tr>%s</w:tr>" % "".join(cells))
    tblpr = ('<w:tblPr><w:tblW w:w="0" w:type="auto"/>'
             "<w:tblBorders>%s</w:tblBorders></w:tblPr>" % borders)
    return "<w:tbl>%s<w:tblGrid>%s</w:tblGrid>%s</w:tbl>" % (tblpr, grid, "".join(body))

# ─── 解析 markdown ────────────────────────────────────────────────
lines = MD_PATH.read_text(encoding="utf-8").splitlines()
i, n = 0, len(lines)
body = []
in_code = False
code_buf = []
listbuf = []          # (text, is_ordered)
num_counter = 0

def flush_list():
    global listbuf, num_counter
    for item_text, ordered in listbuf:
        if ordered:
            num_counter += 1
            body.append(bullet(item_text, num=num_counter))
        else:
            body.append(bullet(item_text))
    listbuf = []
    num_counter = 0

def push_list(text, ordered):
    global num_counter
    if ordered:
        listbuf.append((text, True))
    else:
        listbuf.append((text, False))

while i < n:
    line = lines[i].rstrip()

    if line.startswith("```"):
        if not in_code:
            in_code = True
            code_buf = []
        else:
            flush_list()
            body.append(code_block(code_buf))
            in_code = False
        i += 1
        continue
    if in_code:
        code_buf.append(line)
        i += 1
        continue

    m = re.match(r"^(#{1,4})\s+(.*)", line)
    if m:
        flush_list()
        body.append(heading(len(m.group(1)), m.group(2).strip()))
        i += 1
        continue

    if line.startswith(">"):
        flush_list()
        t = line.lstrip("> ").strip()
        if t:
            body.append(quote(t))
        i += 1
        continue

    if re.match(r"^-{3,}$", line):
        flush_list()
        i += 1
        continue

    if line.startswith("|") and line.endswith("|") and line.count("|") >= 2:
        flush_list()
        rows = []
        while i < n and lines[i].startswith("|"):
            cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                rows.append(cells)
            i += 1
        if rows:
            body.append(table_xml(rows))
        continue

    m = re.match(r"^(\d+)\.\s+(.*)", line)
    if m:
        push_list(m.group(2).strip(), True)
        i += 1
        continue
    m = re.match(r"^[-*]\s+(.*)", line)
    if m:
        push_list(m.group(1).strip(), False)
        i += 1
        continue

    if not line.strip():
        flush_list()
        i += 1
        continue
    flush_list()
    body.append(para(inline_runs(line.strip())))
    i += 1

flush_list()
if in_code:
    body.append(code_block(code_buf))

# ─── 组装 OOXML 包 ────────────────────────────────────────────────
SECT = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440"/>'
        "</w:sectPr>")

DOCUMENT_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<w:document xmlns:w="%s">'
    "<w:body>%s%s</w:body></w:document>"
) % (W, "".join(body), SECT)

STYLES_XML = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<w:styles xmlns:w="%s">'
    "<w:docDefaults><w:rPrDefault><w:rPr>"
    '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="\u5b8b\u4f53"/>'
    '<w:sz w:val="21"/><w:szCs w:val="21"/>'
    "</w:rPr></w:rPrDefault></w:docDefaults>"
    '<w:style w:type="paragraph" w:default="1" w:styleId="Normal">'
    '<w:name w:val="Normal"/></w:style>'
    '<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/>'
    '<w:basedOn w:val="Normal"/><w:next w:val="Normal"/>'
    "<w:rPr><w:b/><w:color w:val=\"2E74B5\"/><w:sz w:val=\"32\"/>"
    '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="\u5fae\u8f6f\u96c5\u9ed1"/>'
    "</w:rPr><w:pPr><w:spacing w:before=\"240\" w:after=\"120\"/></w:pPr></w:style>"
    '<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/>'
    '<w:basedOn w:val="Normal"/><w:next w:val="Normal"/>'
    "<w:rPr><w:b/><w:color w:val=\"2E74B5\"/><w:sz w:val=\"26\"/>"
    '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="\u5fae\u8f6f\u96c5\u9ed1"/>'
    "</w:rPr><w:pPr><w:spacing w:before=\"200\" w:after=\"100\"/></w:pPr></w:style>"
    '<w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/>'
    '<w:basedOn w:val="Normal"/><w:next w:val="Normal"/>'
    "<w:rPr><w:b/><w:color w:val=\"2E74B5\"/><w:sz w:val=\"23\"/>"
    '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="\u5fae\u8f6f\u96c5\u9ed1"/>'
    "</w:rPr><w:pPr><w:spacing w:before=\"160\" w:after=\"80\"/></w:pPr></w:style>"
    '<w:style w:type="paragraph" w:styleId="Heading4"><w:name w:val="heading 4"/>'
    '<w:basedOn w:val="Normal"/><w:next w:val="Normal"/>'
    "<w:rPr><w:b/><w:sz w:val=\"22\"/>"
    '<w:rFonts w:ascii="Calibri" w:hAnsi="Calibri" w:eastAsia="\u5fae\u8f6f\u96c5\u9ed1"/>'
    "</w:rPr><w:pPr><w:spacing w:before=\"120\" w:after=\"60\"/></w:pPr></w:style>"
    "</w:styles>"
) % W

CONTENT_TYPES = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Types xmlns="%s">'
    '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
    '<Default Extension="xml" ContentType="application/xml"/>'
    '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
    '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
    "</Types>"
) % CT

RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="%s">'
    '<Relationship Id="rId1" Type="%s/officeDocument" Target="word/document.xml"/>'
    "</Relationships>"
) % (PR, R)

DOC_RELS = (
    '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    '<Relationships xmlns="%s">'
    '<Relationship Id="rId1" Type="%s/styles" Target="styles.xml"/>'
    "</Relationships>"
) % (PR, R)

with zipfile.ZipFile(DOCX_PATH, "w", zipfile.ZIP_DEFLATED) as z:
    z.writestr("[Content_Types].xml", CONTENT_TYPES)
    z.writestr("_rels/.rels", RELS)
    z.writestr("word/document.xml", DOCUMENT_XML)
    z.writestr("word/_rels/document.xml.rels", DOC_RELS)
    z.writestr("word/styles.xml", STYLES_XML)

# ─── 校验 ─────────────────────────────────────────────────────────
with zipfile.ZipFile(DOCX_PATH) as z:
    names = z.namelist()
    docxml = z.read("word/document.xml").decode("utf-8")
n_para = docxml.count("<w:p>")
n_tbl = docxml.count("<w:tbl>")
n_head = len(re.findall(r'<w:pStyle w:val="Heading\d"/>', docxml))
print("OK -> %s (%d bytes)" % (DOCX_PATH.name, DOCX_PATH.stat().st_size))
print("parts:", [p for p in names if not p.endswith("/")])
print("paragraphs:", n_para, "tables:", n_tbl, "headings:", n_head)
print("first title found:", "企业知识库 RAG" in docxml)
