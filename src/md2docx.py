#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 reports/main_report.md 渲染成 DOCX（供 LibreOffice 转 PDF）。

排版策略（v2，紧凑版）：
- 不按章强制分页；章标题用蓝色分隔线区分，正文连排；
- 正文 10.5pt / 1.45 倍行距 / 首行缩进 2 字符，页面留白 2.2cm；
- 表格：按内容自动分配列宽、浅色表头、细横线（无竖线）、行内居中、跨页重复表头；
- 图：满宽通栏，高度上限 11.2cm，图注紧随图后；
- 页眉（短标题 + 日期）与页脚（第 X 页 / 共 Y 页），首页不显示。

支持子集：#/##/###、（表格）、（图）、``` 代码块、- 列表、1. 列表、**粗体**、`行内代码`、--- 分隔线。
"""
from __future__ import annotations

import json
import os
import re
import sys
import unicodedata
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
BODY_FONT = "宋体"
HEAD_FONT = "黑体"
CODE_FONT = "Consolas"
ACCENT = RGBColor(0x1F, 0x4E, 0x79)
GREY = RGBColor(0x59, 0x59, 0x59)
LIGHT = RGBColor(0x7F, 0x7F, 0x7F)

PAGE_W = 21.0          # A4 宽 cm
MARGIN = 2.2           # 四边留白 cm
TEXT_W = PAGE_W - 2 * MARGIN      # 正文宽 16.6cm
FIG_MAX_H = float(__import__("os").environ.get("MD2DOCX_FIG_H", "10.4"))  # 单图最大高度 cm

RUN_BODY = 10.5
RUN_TABLE = 9.0
RUN_CAPTION = 8.5


# ---------------------------------------------------------------- 基础工具
def set_font(run, name, size=None, bold=None, color=None, italic=None):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if size:
        run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color
    return run


def dwidth(text: str) -> int:
    """粗略显示宽度：CJK 记 2，西文记 1。"""
    text = text.replace("\\|", "|").replace("**", "").replace("`", "")
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _shd(fill):
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    return shd


# Word 对 pPr / tcPr / tblPr 的子元素顺序敏感，必须按 schema 顺序插入
PPR_AFTER_SHD = (
    "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap",
    "w:overflowPunct", "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN",
    "w:bidi", "w:adjustRightInd", "w:snapToGrid", "w:spacing", "w:ind",
    "w:contextualSpacing", "w:mirrorIndents", "w:suppressOverlap", "w:jc",
    "w:textDirection", "w:textAlignment", "w:textboxTightWrap",
    "w:outlineLvl", "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr", "w:pPrChange",
)
PPR_AFTER_PBDR = ("w:shd",) + PPR_AFTER_SHD
TCPR_AFTER_SHD = ("w:noWrap", "w:tcMar", "w:textDirection", "w:tcFitText",
                  "w:vAlign", "w:hideMark")


def _put(parent, el, tag, successors):
    for old in parent.findall(qn(tag)):
        parent.remove(old)
    parent.insert_element_before(el, *successors)


def shade_par(p, fill):
    pPr = p._p.get_or_add_pPr()
    _put(pPr, _shd(fill), "w:shd", PPR_AFTER_SHD)


def shade_cell(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    _put(tcPr, _shd(fill), "w:shd", TCPR_AFTER_SHD)


def para_border(p, edge="bottom", sz=6, color="BFBFBF", space=1):
    pPr = p._p.get_or_add_pPr()
    pbdr = pPr.find(qn("w:pBdr"))
    if pbdr is None:
        pbdr = OxmlElement("w:pBdr")
        pPr.insert_element_before(pbdr, *PPR_AFTER_PBDR)
    line = OxmlElement(f"w:{edge}")
    line.set(qn("w:val"), "single")
    line.set(qn("w:sz"), str(sz))
    line.set(qn("w:space"), str(space))
    line.set(qn("w:color"), color)
    pbdr.append(line)


def add_field(par, instr, size=8.5, color=GREY):
    run = par.add_run()
    set_font(run, BODY_FONT, size, color=color)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = f" {instr} "
    sep = OxmlElement("w:fldChar")
    sep.set(qn("w:fldCharType"), "separate")
    txt = OxmlElement("w:t")
    txt.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for node in (begin, it, sep, txt, end):
        run._r.append(node)


# ---------------------------------------------------------------- 行内解析
CJK = r"\u3000-\u303f\u4e00-\u9fff\uff00-\uffef"
CJK_SPACE = re.compile(rf"([{CJK}])[ \t]+([{CJK}])")


def tidy(text: str) -> str:
    """去掉中文之间的多余空格（两端对齐时这些空格会被拉成大洞）。"""
    prev = None
    while prev != text:
        prev = text
        text = CJK_SPACE.sub(r"\1\2", text)
    return text


def add_rich(par, text, size=RUN_BODY, base_bold=False, color=None, italic=None):
    """**bold** 与 `code` 的行内解析。"""
    text = text.replace("\\|", "|")
    for part in re.split(r"(\*\*.+?\*\*|`[^`]+`)", text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**") and len(part) > 4:
            r = par.add_run(tidy(part[2:-2]))
            set_font(r, BODY_FONT, size, bold=True, color=color, italic=italic)
        elif part.startswith("`") and part.endswith("`") and len(part) > 2:
            r = par.add_run(part[1:-1])
            set_font(r, CODE_FONT, size - 0.8, bold=base_bold,
                     color=RGBColor(0x9C, 0x27, 0x00))
        else:
            r = par.add_run(tidy(part))
            set_font(r, BODY_FONT, size, bold=base_bold, color=color, italic=italic)


# ---------------------------------------------------------------- 各类块
def masthead(doc, title, subtitle):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    set_font(p.add_run(title), HEAD_FONT, 20, bold=True, color=ACCENT)

    if subtitle:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(10)
        p.paragraph_format.keep_with_next = True
        set_font(p.add_run(subtitle), HEAD_FONT, 12.5, bold=False, color=RGBColor(0x33, 0x33, 0x33))
        para_border(p, "bottom", sz=12, color="1F4E79", space=6)


def meta_line(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.15
    add_rich(p, text, size=9, color=LIGHT)


def heading(doc, text, level):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.keep_with_next = True
    if level == 2:                      # 章
        pf.space_before = Pt(14)
        pf.space_after = Pt(8)
        set_font(p.add_run(text), HEAD_FONT, 15, bold=True, color=ACCENT)
        para_border(p, "bottom", sz=8, color="1F4E79", space=3)
    elif level == 3:                    # 节
        pf.space_before = Pt(10)
        pf.space_after = Pt(4)
        set_font(p.add_run(text), HEAD_FONT, 11.5, bold=True, color=RGBColor(0, 0, 0))
    else:
        pf.space_before = Pt(10)
        pf.space_after = Pt(4)
        set_font(p.add_run(text), HEAD_FONT, 12.5, bold=True, color=ACCENT)
    return p


def add_rule(doc, before=2, after=8):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = Pt(1)
    set_font(p.add_run(" "), BODY_FONT, 1, color=RGBColor(0xFF, 0xFF, 0xFF))
    para_border(p, "bottom", sz=6, color="C9D3E0", space=1)


def _tbl_header():
    th = OxmlElement("w:tblHeader")
    th.set(qn("w:val"), "true")
    return th


def _tbl_xml(t, total_cm):
    """按 schema 顺序写 tblW / tblBorders / tblLayout / tblCellMar。"""
    tblPr = t._tbl.tblPr
    for tag in ("w:tblW", "w:tblBorders", "w:tblLayout", "w:tblCellMar"):
        for old in tblPr.findall(qn(tag)):
            tblPr.remove(old)

    tw = OxmlElement("w:tblW")
    tw.set(qn("w:type"), "dxa")
    tw.set(qn("w:w"), str(int(total_cm * 567)))
    tblPr.insert_element_before(tw, "w:jc", "w:tblCellSpacing", "w:tblInd",
                                "w:tblBorders", "w:shd", "w:tblLayout",
                                "w:tblCellMar", "w:tblLook")

    borders = OxmlElement("w:tblBorders")
    for edge, sz, color in (("top", 10, "7F7F7F"), ("bottom", 10, "7F7F7F"),
                            ("insideH", 4, "D0D7E2")):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single")
        e.set(qn("w:sz"), str(sz))
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), color)
        borders.append(e)
    for edge in ("left", "right", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "nil")
        borders.append(e)
    tblPr.insert_element_before(borders, "w:shd", "w:tblLayout",
                                "w:tblCellMar", "w:tblLook")

    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.insert_element_before(layout, "w:tblCellMar", "w:tblLook")

    mar = OxmlElement("w:tblCellMar")
    for edge, w in (("top", 28), ("bottom", 28), ("left", 85), ("right", 85)):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:w"), str(w))
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    tblPr.insert_element_before(mar, "w:tblLook")


def add_table(doc, rows):
    header, body = rows[0], rows[1:]

    # 内容驱动的列宽：按各列最长内容的 0.7 次方分配，限幅后再归一
    scores = []
    for j in range(len(header)):
        vals = [r[j] for r in rows]
        s = max(min(dwidth(v), 46) for v in vals)
        scores.append(max(s, 5) ** 0.7)
    total = sum(scores) or 1
    fracs = [s / total for s in scores]
    floor = 0.07
    fracs = [max(f, floor) for f in fracs]
    norm = sum(fracs)
    widths = [TEXT_W * f / norm for f in fracs]

    t = doc.add_table(rows=1 + len(body), cols=len(header))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    _tbl_xml(t, sum(widths))
    for i, gc in enumerate(t._tbl.tblGrid.findall(qn("w:gridCol"))):
        gc.set(qn("w:w"), str(int(widths[i] * 567)))
    for row in t.rows:
        for i, cell in enumerate(row.cells):
            cell.width = Cm(widths[i])

    for j, h in enumerate(header):
        cell = t.rows[0].cells[j]
        cell.text = ""
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        shade_cell(cell, "EDF2F9")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.0
        add_rich(p, h, size=RUN_TABLE, base_bold=True, color=ACCENT)

    _put(t.rows[0]._tr.get_or_add_trPr(), _tbl_header(), "w:tblHeader",
         ("w:tblCellSpacing", "w:jc", "w:hidden", "w:ins", "w:del", "w:trPrChange"))

    num_re = re.compile(r"^[−\-+]?[\d,]+(\.\d+)?%?$")
    # 整列判定：一列里 ≥60% 是纯数字才整列右对齐，避免同列混排
    right_cols = []
    for j in range(len(header)):
        vals = [r[j].strip() for r in body if r[j].strip()]
        hit = sum(1 for v in vals if num_re.match(v))
        right_cols.append(bool(vals) and hit / len(vals) >= 0.6)

    for i, row in enumerate(body, 1):
        cant = OxmlElement("w:cantSplit")
        cant.set(qn("w:val"), "true")
        _put(t.rows[i]._tr.get_or_add_trPr(), cant, "w:cantSplit",
             ("w:trHeight", "w:tblHeader", "w:tblCellSpacing", "w:jc", "w:hidden"))
        for j, val in enumerate(row):
            cell = t.rows[i].cells[j]
            cell.text = ""
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if i % 2 == 0:
                shade_cell(cell, "F7F9FC")
            p = cell.paragraphs[0]
            p.alignment = (WD_ALIGN_PARAGRAPH.RIGHT if right_cols[j]
                           else WD_ALIGN_PARAGRAPH.LEFT)
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.line_spacing = 1.0
            add_rich(p, val, size=RUN_TABLE)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing = Pt(6)
    set_font(spacer.add_run(""), BODY_FONT, 3)


# 逐图定稿高度（cm）：10.4 的默认上限会让个别图被顶到下一页，留出半页空白，
# 这里把实测需要收紧的图单独钉住（由 _tools/layout_fit.py 量出来）。
FIG_H_DEFAULT = {6: 8.8}
FIG_HMAP = dict(FIG_H_DEFAULT)
try:
    FIG_HMAP.update({int(k): float(v) for k, v in
                     json.loads(os.environ.get("MD2DOCX_FIG_HMAP", "{}")).items()})
except Exception:
    pass


def add_figure(doc, path, caption):
    from PIL import Image

    m = re.search(r"图\s*(\d+)", caption or "")
    fif = int(m.group(1)) if m else 0
    cap_h = FIG_HMAP.get(fif, FIG_MAX_H)

    w_px, h_px = Image.open(path).size
    ratio = h_px / w_px
    width_cm = min(TEXT_W, cap_h / ratio if ratio > 0 else TEXT_W)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(6)
    pf.space_after = Pt(3)
    pf.keep_with_next = bool(caption)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    if caption:
        c = doc.add_paragraph()
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.space_before = Pt(0)
        c.paragraph_format.space_after = Pt(9)
        c.paragraph_format.line_spacing = 1.2
        add_rich(c, caption, size=RUN_CAPTION, color=GREY)


def add_code(doc, block):
    for line in block:
        p = doc.add_paragraph()
        pf = p.paragraph_format
        pf.left_indent = Cm(0.35)
        pf.space_before = Pt(0)
        pf.space_after = Pt(0)
        pf.line_spacing = 1.0
        shade_par(p, "F4F6F9")
        set_font(p.add_run(line if line.strip() else " "), CODE_FONT, 7.8)
    tail = doc.add_paragraph()
    tail.paragraph_format.space_before = Pt(0)
    tail.paragraph_format.space_after = Pt(0)
    tail.paragraph_format.line_spacing = Pt(6)


def add_formula(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pf = p.paragraph_format
    pf.space_before = Pt(4)
    pf.space_after = Pt(8)
    pf.line_spacing = 1.3
    set_font(p.add_run(text.strip()), "Cambria Math", 11.5)


def add_bullet(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(0.9)
    pf.first_line_indent = Cm(-0.45)
    pf.space_before = Pt(0)
    pf.space_after = Pt(3)
    pf.line_spacing = 1.42
    set_font(p.add_run("▪ "), BODY_FONT, 9, color=ACCENT)
    add_rich(p, text)


def add_numbered(doc, num, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.left_indent = Cm(0.9)
    pf.first_line_indent = Cm(-0.45)
    pf.space_before = Pt(0)
    pf.space_after = Pt(3)
    pf.line_spacing = 1.42
    set_font(p.add_run(f"{num}. "), BODY_FONT, RUN_BODY, bold=True, color=ACCENT)
    add_rich(p, text)


def add_body(doc, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(5)
    pf.line_spacing = 1.40
    pf.first_line_indent = Pt(RUN_BODY * 2)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_rich(p, text)


# ---------------------------------------------------------------- 页眉页脚
def build_header_footer(doc, short_title):
    sec = doc.sections[0]
    sec.different_first_page_header_footer = True

    hp = sec.header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.LEFT
    hp.paragraph_format.space_after = Pt(2)
    hp.paragraph_format.tab_stops.add_tab_stop(Cm(TEXT_W), WD_TAB_ALIGNMENT.RIGHT)
    set_font(hp.add_run(short_title), BODY_FONT, 8, color=LIGHT)
    hp.add_run("\t")
    set_font(hp.add_run("2026-12-09 ｜ v1.0"), BODY_FONT, 8, color=LIGHT)
    para_border(hp, "bottom", sz=4, color="D9D9D9", space=2)

    fp = sec.footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    set_font(fp.add_run("第 "), BODY_FONT, 8.5, color=GREY)
    add_field(fp, "PAGE")
    set_font(fp.add_run(" 页 / 共 "), BODY_FONT, 8.5, color=GREY)
    add_field(fp, "NUMPAGES")
    set_font(fp.add_run(" 页"), BODY_FONT, 8.5, color=GREY)


# ---------------------------------------------------------------- 主流程
def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "reports" / "main_report.md"
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else src.with_suffix(".docx")
    lines = src.read_text(encoding="utf-8").splitlines()

    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(MARGIN)
    sec.bottom_margin = Cm(MARGIN)
    sec.left_margin = Cm(MARGIN)
    sec.right_margin = Cm(MARGIN)
    sec.header_distance = Cm(1.1)
    sec.footer_distance = Cm(1.1)

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = Pt(RUN_BODY)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY_FONT)
    normal.paragraph_format.line_spacing = 1.45
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.widow_control = True

    # ---- 报头：标题 + 副标题 + 样本/版本行（不单独占一页）
    idx = 0
    while idx < len(lines) and not lines[idx].strip():
        idx += 1
    title = lines[idx][2:].strip() if lines[idx].startswith("# ") else "main_report"
    if lines[idx].startswith("# "):
        idx += 1
        sub, j = "", idx
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j < len(lines) and lines[j].startswith("## "):
            sub = lines[j][3:].strip()
            idx = j + 1
        masthead(doc, title, sub)
        build_header_footer(doc, title)
        n_meta = 0
        while idx < len(lines) and n_meta < 3:
            cur = lines[idx].strip()
            if not cur:
                idx += 1
                continue
            if cur.startswith(("---", "#", "|", "!", "-", "```")):
                break
            meta_line(doc, cur)
            n_meta += 1
            idx += 1

    i = idx
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue

        # 代码块
        if line.startswith("```"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            i += 1
            add_code(doc, block)
            continue

        # 4 空格缩进 = 公式行
        if line.startswith("    ") and not line.startswith("```"):
            add_formula(doc, line)
            i += 1
            continue

        m = re.match(r"^(#{1,3})\s+(.*)$", line)
        if m:
            level = len(m.group(1))
            text = m.group(2).strip()
            heading(doc, text, level)
            i += 1
            continue

        # 分隔线：不换页，画细线
        if line.strip() == "---":
            add_rule(doc)
            i += 1
            continue

        # 图
        m = re.match(r"^!\[(.*?)\]\((.*?)\)", line)
        if m:
            alt, rel = m.group(1), m.group(2)
            path = (ROOT / rel).resolve() if not Path(rel).is_absolute() else Path(rel)
            if not path.exists():
                path = (src.parent / rel).resolve()
            cap = ""
            if i + 2 < len(lines) and lines[i + 2].startswith("**图"):
                cap = lines[i + 2].strip()
                i += 2
            if path.exists():
                add_figure(doc, path, cap)
            else:
                add_body(doc, f"[缺图] {rel}")
            i += 1
            continue

        # 表格
        if line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                raw = lines[i].strip()
                if not re.match(r"^[\s:\-|]+$", raw):
                    cells = [c.strip() for c in re.split(r"(?<!\\)\|", raw.strip("|"))]
                    rows.append(cells)
                i += 1
            if rows:
                w = max(len(r) for r in rows)
                rows = [r[:w] + [""] * (w - len(r)) for r in rows]
                add_table(doc, rows)
            continue

        # 无序列表
        if line.startswith("- "):
            add_bullet(doc, line[2:].strip())
            i += 1
            continue

        # 有序列表
        m = re.match(r"^(\d+)\.\s+(.*)$", line)
        if m:
            add_numbered(doc, m.group(1), m.group(2))
            i += 1
            continue

        add_body(doc, line)
        i += 1

    doc.core_properties.title = title or "main_report"
    doc.core_properties.subject = "上证 50ETF 期权 raw SVI 曲面复现与波动率风险溢价"
    doc.save(dst)
    print(f"[docx] {dst}  ({dst.stat().st_size/1e3:.0f} KB)")


if __name__ == "__main__":
    main()
