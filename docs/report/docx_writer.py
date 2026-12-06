"""Minimal Word (.docx) writer: headings, paragraphs, lists, tables, images, equations, fields.

Standard library + Pillow + matplotlib only (no python-docx needed). A .docx is a ZIP of XML
files; this module writes those files directly.
"""

from __future__ import annotations

import os
import re
import zipfile
from xml.sax.saxutils import escape

from PIL import Image

EMU_PER_CM = 360000
TWIP_PER_CM = 567

W_NS = ('xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
        'xmlns:wp="http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing" '
        'xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
        'xmlns:pic="http://schemas.openxmlformats.org/drawingml/2006/picture"')

FONT = "Times New Roman"
MONO = "Consolas"


def _t(text: str) -> str:
    return f'<w:t xml:space="preserve">{escape(text)}</w:t>'


def runs(text: str, size: int = 0, color: str = "") -> str:
    """Inline markup: **bold**, *italic*, `code`, ^{sup}, _{sub}."""
    out = []
    for part in re.split(r"(\*\*.+?\*\*|\*[^*\s][^*]*?\*|`[^`]+`|\^\{[^}]+\}|_\{[^}]+\})", text):
        if not part:
            continue
        rpr = []
        if part.startswith("**"):
            part, rpr = part[2:-2], ["<w:b/>"]
        elif part.startswith("`"):
            part, rpr = part[1:-1], [f'<w:rFonts w:ascii="{MONO}" w:hAnsi="{MONO}" w:cs="{MONO}"/>',
                                     '<w:sz w:val="21"/>', '<w:shd w:val="clear" w:color="auto" w:fill="EEF1F5"/>']
        elif part.startswith("*") and len(part) > 2:
            part, rpr = part[1:-1], ["<w:i/>"]
        elif part.startswith("^{"):
            part, rpr = part[2:-1], ['<w:vertAlign w:val="superscript"/>']
        elif part.startswith("_{"):
            part, rpr = part[2:-1], ['<w:vertAlign w:val="subscript"/>']
        if size:
            rpr.append(f'<w:sz w:val="{size}"/>')
        if color:
            rpr.append(f'<w:color w:val="{color}"/>')
        out.append(f"<w:r>{'<w:rPr>' + ''.join(rpr) + '</w:rPr>' if rpr else ''}{_t(part)}</w:r>")
    return "".join(out)


class Doc:
    def __init__(self, build_dir: str, title: str, header_text: str):
        self.body: list[str] = []
        self.media: list[tuple[str, str]] = []      # (rid, path)
        self.build_dir = build_dir
        self.title, self.header_text = title, header_text
        self.fig_n = self.tab_n = self.eq_n = 0
        self.chapter = 0
        self._pic_id = 100
        self._bm = 0
        os.makedirs(build_dir, exist_ok=True)
        self.text_width_cm = (11906 - 1800 - 1440) / TWIP_PER_CM

    # ---------------------------------------------------------------- text
    def raw(self, xml: str) -> None:
        self.body.append(xml)

    def para(self, text: str = "", style: str = "", align: str = "", keep_next: bool = False,
             size: int = 0, color: str = "", space_after: int = -1, page_break_before: bool = False) -> None:
        ppr = []
        if style:
            ppr.append(f'<w:pStyle w:val="{style}"/>')
        if keep_next:
            ppr.append("<w:keepNext/>")
        if page_break_before:
            ppr.append("<w:pageBreakBefore/>")
        if space_after >= 0:
            ppr.append(f'<w:spacing w:after="{space_after}"/>')
        if align:
            ppr.append(f'<w:jc w:val="{align}"/>')
        self.body.append(f"<w:p><w:pPr>{''.join(ppr)}</w:pPr>{runs(text, size, color)}</w:p>")

    p = para

    def h1(self, text: str, numbered: bool = True) -> None:
        if numbered:
            self.chapter += 1
            self.fig_n = self.tab_n = self.eq_n = 0
            text = f"Chapter {self.chapter}: {text}"
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr>{runs(text)}</w:p>')

    def h2(self, text: str) -> None:
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="Heading2"/></w:pPr>{runs(text)}</w:p>')

    def h3(self, text: str) -> None:
        self.body.append(f'<w:p><w:pPr><w:pStyle w:val="Heading3"/></w:pPr>{runs(text)}</w:p>')

    def bullets(self, items, numbered: bool = False) -> None:
        num = 2 if numbered else 1
        if numbered:   # restart numbering for every list
            self._num_restarts = getattr(self, "_num_restarts", 0) + 1
            num = 100 + self._num_restarts
        for it in items:
            self.body.append(f'<w:p><w:pPr><w:pStyle w:val="ListParagraph"/><w:numPr><w:ilvl w:val="0"/>'
                             f'<w:numId w:val="{num}"/></w:numPr></w:pPr>{runs(it)}</w:p>')

    def numbered(self, items) -> None:
        self.bullets(items, numbered=True)

    def code(self, text: str) -> None:
        lines = text.strip("\n").split("\n")
        for i, ln in enumerate(lines):
            sp = '<w:spacing w:before="0" w:after="0"/>' if i < len(lines) - 1 else '<w:spacing w:before="0" w:after="160"/>'
            self.body.append(f'<w:p><w:pPr><w:pStyle w:val="Code"/>{sp}</w:pPr>'
                             f'<w:r>{_t(ln if ln else " ")}</w:r></w:p>')

    def note(self, text: str) -> None:
        """Shaded call-out box (a one-cell table)."""
        self.body.append(
            '<w:tbl><w:tblPr><w:tblW w:w="8666" w:type="dxa"/><w:tblBorders>'
            '<w:left w:val="single" w:sz="24" w:space="0" w:color="2E75B6"/></w:tblBorders>'
            '<w:tblCellMar><w:left w:w="160" w:type="dxa"/><w:right w:w="160" w:type="dxa"/></w:tblCellMar>'
            '</w:tblPr><w:tblGrid><w:gridCol w:w="8666"/></w:tblGrid><w:tr><w:tc><w:tcPr><w:tcW w:w="8666" w:type="dxa"/>'
            '<w:shd w:val="clear" w:color="auto" w:fill="EAF2FB"/></w:tcPr>'
            f'<w:p><w:pPr><w:spacing w:before="80" w:after="80"/><w:jc w:val="both"/></w:pPr>{runs(text)}</w:p>'
            '</w:tc></w:tr></w:tbl>')
        self.para("", space_after=0)

    def page_break(self) -> None:
        self.body.append('<w:p><w:r><w:br w:type="page"/></w:r></w:p>')

    # ---------------------------------------------------------------- captions
    def _caption(self, kind: str, n: int, text: str) -> str:
        label = f"{self.chapter}.{n}" if self.chapter else str(n)
        style = "FigureCaption" if kind == "Figure" else "TableCaption"
        return (f'<w:p><w:pPr><w:pStyle w:val="{style}"/></w:pPr>'
                f'<w:r><w:rPr><w:b/></w:rPr>{_t(f"{kind} {label}: ")}</w:r>{runs(text)}</w:p>')

    # ---------------------------------------------------------------- images
    def _add_media(self, path: str) -> str:
        rid = f"rIdImg{len(self.media) + 1}"
        self.media.append((rid, path))
        return rid

    def _inline(self, path: str, width_cm: float, max_h_cm: float = 21.0) -> str:
        w, h = Image.open(path).size
        wcm = width_cm
        hcm = wcm * h / w
        if hcm > max_h_cm:
            hcm, wcm = max_h_cm, max_h_cm * w / h
        cx, cy = int(wcm * EMU_PER_CM), int(hcm * EMU_PER_CM)
        rid = self._add_media(path)
        self._pic_id += 1
        pid = self._pic_id
        name = escape(os.path.basename(path))
        return (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
                f'<wp:extent cx="{cx}" cy="{cy}"/><wp:docPr id="{pid}" name="Picture {pid}"/>'
                f'<wp:cNvGraphicFramePr><a:graphicFrameLocks noChangeAspect="1"/></wp:cNvGraphicFramePr>'
                f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture">'
                f'<pic:pic><pic:nvPicPr><pic:cNvPr id="{pid}" name="{name}"/><pic:cNvPicPr/></pic:nvPicPr>'
                f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
                f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
                f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData>'
                f'</a:graphic></wp:inline></w:drawing></w:r>')

    def figure(self, path: str, caption: str, width_cm: float = 15.0, max_h_cm: float = 20.0) -> str:
        self.fig_n += 1
        self.body.append(f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="60"/><w:jc w:val="center"/>'
                         f'</w:pPr>{self._inline(path, width_cm, max_h_cm)}</w:p>')
        self.body.append(self._caption("Figure", self.fig_n, caption))
        return f"{self.chapter}.{self.fig_n}"

    def figure_pair(self, paths, caption: str, width_cm: float = 7.5) -> str:
        self.fig_n += 1
        imgs = "".join(self._inline(p, width_cm) + '<w:r><w:t xml:space="preserve">  </w:t></w:r>' for p in paths)
        self.body.append(f'<w:p><w:pPr><w:keepNext/><w:spacing w:before="120" w:after="60"/><w:jc w:val="center"/>'
                         f'</w:pPr>{imgs}</w:p>')
        self.body.append(self._caption("Figure", self.fig_n, caption))
        return f"{self.chapter}.{self.fig_n}"

    def next_fig(self) -> str:
        return f"{self.chapter}.{self.fig_n + 1}"

    def next_tab(self) -> str:
        return f"{self.chapter}.{self.tab_n + 1}"

    # ---------------------------------------------------------------- equations
    def equation(self, latex: str, fontsize: int = 15) -> str:
        """Display equation rendered with matplotlib mathtext, numbered (chapter.n) at the right."""
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        matplotlib.rcParams["mathtext.fontset"] = "cm"
        self.eq_n += 1
        idx = len(os.listdir(self.build_dir))
        path = os.path.join(self.build_dir, f"eq_{idx:03d}.png")
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, f"${latex}$", fontsize=fontsize)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.04, transparent=False, facecolor="white")
        plt.close(fig)
        w, h = Image.open(path).size
        width_cm = min(w / 300 * 2.54, self.text_width_cm - 2.2)
        label = f"({self.chapter}.{self.eq_n})"
        mid = int(self.text_width_cm / 2 * TWIP_PER_CM)
        right = int(self.text_width_cm * TWIP_PER_CM)
        self.body.append(
            f'<w:p><w:pPr><w:tabs><w:tab w:val="center" w:pos="{mid}"/><w:tab w:val="right" w:pos="{right}"/></w:tabs>'
            f'<w:spacing w:before="100" w:after="100" w:line="240" w:lineRule="auto"/></w:pPr>'
            f'<w:r><w:tab/></w:r>{self._inline(path, width_cm)}<w:r><w:tab/></w:r>{runs(label)}</w:p>')
        return label

    # ---------------------------------------------------------------- tables
    def table(self, header, rows, widths=None, caption: str = "", font_size: int = 20, align=None) -> str:
        n = len(header)
        total = 8666
        widths = widths or [1] * n
        s = sum(widths)
        tw = [int(total * w / s) for w in widths]
        tw[-1] += total - sum(tw)
        label = ""
        if caption:
            self.tab_n += 1
            label = f"{self.chapter}.{self.tab_n}"
            self.body.append(self._caption("Table", self.tab_n, caption))
        b = '<w:{0} w:val="single" w:sz="4" w:space="0" w:color="8EA9C8"/>'
        borders = "".join(b.format(x) for x in ("top", "left", "bottom", "right", "insideH", "insideV"))
        x = [f'<w:tbl><w:tblPr><w:tblW w:w="{total}" w:type="dxa"/><w:jc w:val="center"/>'
             f'<w:tblBorders>{borders}</w:tblBorders><w:tblLayout w:type="fixed"/>'
             f'<w:tblCellMar><w:top w:w="40" w:type="dxa"/><w:left w:w="90" w:type="dxa"/>'
             f'<w:bottom w:w="40" w:type="dxa"/><w:right w:w="90" w:type="dxa"/></w:tblCellMar></w:tblPr>'
             f'<w:tblGrid>{"".join(f"<w:gridCol w:w=\"{w}\"/>" for w in tw)}</w:tblGrid>']

        def row(cells, head=False, shade=""):
            r = ['<w:tr><w:trPr><w:cantSplit/>' + ('<w:tblHeader/>' if head else '') + '</w:trPr>']
            for i, c in enumerate(cells):
                fill = "1F4E79" if head else shade
                sh = f'<w:shd w:val="clear" w:color="auto" w:fill="{fill}"/>' if fill else ""
                jc = (align[i] if align else "left") if not head else "center"
                txt = str(c)
                r.append(f'<w:tc><w:tcPr><w:tcW w:w="{tw[i]}" w:type="dxa"/>{sh}<w:vAlign w:val="center"/></w:tcPr>'
                         f'<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/>'
                         f'<w:jc w:val="{jc}"/></w:pPr>'
                         f'{runs(("**" + txt + "**") if head else txt, font_size, "FFFFFF" if head else "")}</w:p></w:tc>')
            r.append("</w:tr>")
            return "".join(r)

        x.append(row(header, head=True))
        for k, rr in enumerate(rows):
            x.append(row(rr, shade="F2F6FB" if k % 2 else ""))
        x.append("</w:tbl>")
        self.body.append("".join(x))
        self.para("", space_after=0)
        return label

    # ---------------------------------------------------------------- fields
    def toc(self, instr: str = 'TOC \\o "1-3" \\h \\z \\u', placeholder: str = "Right-click and choose Update Field to fill in.") -> None:
        self.body.append(
            '<w:p><w:r><w:fldChar w:fldCharType="begin" w:dirty="true"/></w:r>'
            f'<w:r><w:instrText xml:space="preserve"> {instr} </w:instrText></w:r>'
            '<w:r><w:fldChar w:fldCharType="separate"/></w:r>'
            f'<w:r><w:rPr><w:i/><w:color w:val="808080"/></w:rPr>{_t(placeholder)}</w:r>'
            '<w:r><w:fldChar w:fldCharType="end"/></w:r></w:p>')

    def section_break(self, page_fmt: str = "lowerRoman", start: int = 1, title_pg: bool = True) -> None:
        """End the current section (front matter) here."""
        self.body.append(f'<w:p><w:pPr>{self._sect(page_fmt, start, title_pg)}</w:pPr></w:p>')

    def _sect(self, fmt: str, start: int, title_pg: bool) -> str:
        return ('<w:sectPr><w:headerReference w:type="default" r:id="rIdHdr"/>'
                '<w:footerReference w:type="default" r:id="rIdFtr"/>'
                '<w:pgSz w:w="11906" w:h="16838"/>'
                '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1800" w:header="708" w:footer="708" w:gutter="0"/>'
                f'<w:pgNumType w:fmt="{fmt}" w:start="{start}"/>'
                + ("<w:titlePg/>" if title_pg else "") + "</w:sectPr>")

    # ---------------------------------------------------------------- save
    def save(self, path: str, author: str = "") -> None:
        doc = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document {W_NS}><w:body>'
               + "".join(self.body) + self._sect("decimal", 1, False) + "</w:body></w:document>")
        rels = ['<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>',
                '<Relationship Id="rIdSettings" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/settings" Target="settings.xml"/>',
                '<Relationship Id="rIdNum" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/numbering" Target="numbering.xml"/>',
                '<Relationship Id="rIdHdr" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/header" Target="header1.xml"/>',
                '<Relationship Id="rIdFtr" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>']
        names = {}
        for i, (rid, p) in enumerate(self.media):
            ext = os.path.splitext(p)[1].lower().replace("jpeg", "jpg")
            names[rid] = f"media/image{i + 1}{ext}"
            rels.append(f'<Relationship Id="{rid}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="{names[rid]}"/>')
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("[Content_Types].xml", CONTENT_TYPES)
            z.writestr("_rels/.rels", ROOT_RELS)
            z.writestr("docProps/core.xml", CORE.format(title=escape(self.title), author=escape(author)))
            z.writestr("docProps/app.xml", APP)
            z.writestr("word/document.xml", doc)
            z.writestr("word/_rels/document.xml.rels",
                       '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                       + "".join(rels) + "</Relationships>")
            z.writestr("word/styles.xml", STYLES)
            z.writestr("word/settings.xml", SETTINGS)
            z.writestr("word/numbering.xml", numbering_xml(getattr(self, "_num_restarts", 0)))
            z.writestr("word/header1.xml", HEADER.format(text=escape(self.header_text)))
            z.writestr("word/footer1.xml", FOOTER)
            for rid, p in self.media:
                z.write(p, "word/" + names[rid])


CONTENT_TYPES = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="xml" ContentType="application/xml"/>
<Default Extension="png" ContentType="image/png"/>
<Default Extension="jpg" ContentType="image/jpeg"/>
<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
<Override PartName="/word/settings.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.settings+xml"/>
<Override PartName="/word/numbering.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.numbering+xml"/>
<Override PartName="/word/header1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.header+xml"/>
<Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>
<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>
<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>
</Types>"""

ROOT_RELS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="docProps/core.xml"/>
<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>
</Relationships>"""

CORE = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:dcterms="http://purl.org/dc/terms/" xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<dc:title>{title}</dc:title><dc:creator>{author}</dc:creator></cp:coreProperties>"""

APP = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>Microsoft Office Word</Application></Properties>"""

SETTINGS = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:settings xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:updateFields w:val="true"/><w:defaultTabStop w:val="720"/><w:characterSpacingControl w:val="doNotCompress"/>
<w:compat><w:compatSetting w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"/></w:compat>
</w:settings>"""

HEADER = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="4" w:space="4" w:color="8EA9C8"/></w:pBdr><w:jc w:val="right"/></w:pPr>
<w:r><w:rPr><w:i/><w:sz w:val="18"/><w:color w:val="555555"/></w:rPr><w:t xml:space="preserve">{text}</w:t></w:r></w:p></w:hdr>"""

FOOTER = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:pPr><w:jc w:val="center"/></w:pPr>
<w:r><w:rPr><w:sz w:val="20"/></w:rPr><w:fldChar w:fldCharType="begin"/></w:r><w:r><w:rPr><w:sz w:val="20"/></w:rPr><w:instrText xml:space="preserve"> PAGE </w:instrText></w:r><w:r><w:rPr><w:sz w:val="20"/></w:rPr><w:fldChar w:fldCharType="separate"/></w:r><w:r><w:rPr><w:sz w:val="20"/></w:rPr><w:t>1</w:t></w:r><w:r><w:rPr><w:sz w:val="20"/></w:rPr><w:fldChar w:fldCharType="end"/></w:r></w:p></w:ftr>"""


def numbering_xml(n_restarts: int) -> str:
    bullet = ('<w:abstractNum w:abstractNumId="1"><w:multiLevelType w:val="singleLevel"/>'
              '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="bullet"/><w:lvlText w:val="•"/>'
              '<w:lvlJc w:val="left"/><w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr>'
              '<w:rPr><w:rFonts w:ascii="Symbol" w:hAnsi="Symbol" w:hint="default"/></w:rPr></w:lvl></w:abstractNum>')
    dec = ('<w:abstractNum w:abstractNumId="2"><w:multiLevelType w:val="singleLevel"/>'
           '<w:lvl w:ilvl="0"><w:start w:val="1"/><w:numFmt w:val="decimal"/><w:lvlText w:val="%1."/>'
           '<w:lvlJc w:val="left"/><w:pPr><w:ind w:left="720" w:hanging="360"/></w:pPr></w:lvl></w:abstractNum>')
    nums = '<w:num w:numId="1"><w:abstractNumId w:val="1"/></w:num><w:num w:numId="2"><w:abstractNumId w:val="2"/></w:num>'
    for k in range(1, n_restarts + 1):
        nums += (f'<w:num w:numId="{100 + k}"><w:abstractNumId w:val="2"/>'
                 '<w:lvlOverride w:ilvl="0"><w:startOverride w:val="1"/></w:lvlOverride></w:num>')
    return ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<w:numbering xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            + bullet.replace("•", "") + dec + nums + "</w:numbering>")


def _style(sid, name, ppr="", rpr="", based="Normal", ptype="paragraph", extra=""):
    return (f'<w:style w:type="{ptype}" w:styleId="{sid}"><w:name w:val="{name}"/>'
            + (f'<w:basedOn w:val="{based}"/>' if based else "") + '<w:next w:val="Normal"/>' + extra
            + f'<w:qFormat/><w:pPr>{ppr}</w:pPr><w:rPr>{rpr}</w:rPr></w:style>')


F = f'<w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:cs="{FONT}" w:eastAsia="{FONT}"/>'
STYLES = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
          '<w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
          f'<w:docDefaults><w:rPrDefault><w:rPr>{F}<w:sz w:val="24"/><w:szCs w:val="24"/><w:lang w:val="en-IN"/></w:rPr></w:rPrDefault>'
          '<w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="360" w:lineRule="auto"/></w:pPr></w:pPrDefault></w:docDefaults>'
          + _style("Normal", "Normal", '<w:jc w:val="both"/>', based="")
          + _style("Heading1", "heading 1",
                   '<w:keepNext/><w:pageBreakBefore/><w:pBdr><w:bottom w:val="single" w:sz="8" w:space="4" w:color="1F4E79"/></w:pBdr>'
                   '<w:spacing w:before="0" w:after="360" w:line="240" w:lineRule="auto"/><w:jc w:val="left"/><w:outlineLvl w:val="0"/>',
                   f'{F}<w:b/><w:color w:val="1F4E79"/><w:sz w:val="36"/>')
          + _style("Heading2", "heading 2",
                   '<w:keepNext/><w:spacing w:before="320" w:after="120" w:line="240" w:lineRule="auto"/><w:jc w:val="left"/><w:outlineLvl w:val="1"/>',
                   f'{F}<w:b/><w:color w:val="2E75B6"/><w:sz w:val="28"/>')
          + _style("Heading3", "heading 3",
                   '<w:keepNext/><w:spacing w:before="200" w:after="80" w:line="240" w:lineRule="auto"/><w:jc w:val="left"/><w:outlineLvl w:val="2"/>',
                   f'{F}<w:b/><w:i/><w:color w:val="1F4E79"/><w:sz w:val="25"/>')
          + _style("Title", "Title", '<w:jc w:val="center"/><w:spacing w:after="240" w:line="276" w:lineRule="auto"/>',
                   f'{F}<w:b/><w:color w:val="1F4E79"/><w:sz w:val="44"/>')
          + _style("Subtitle", "Subtitle", '<w:jc w:val="center"/><w:spacing w:after="120" w:line="276" w:lineRule="auto"/>',
                   f'{F}<w:sz w:val="28"/><w:color w:val="404040"/>')
          + _style("Caption", "caption", '<w:jc w:val="center"/><w:spacing w:before="40" w:after="240" w:line="240" w:lineRule="auto"/>',
                   f'{F}<w:i/><w:sz w:val="20"/><w:color w:val="333333"/>')
          + _style("FigureCaption", "Figure Caption", "", "", based="Caption")
          + _style("TableCaption", "Table Caption", '<w:keepNext/><w:spacing w:before="200" w:after="80"/>', "", based="Caption")
          + _style("Code", "Code", '<w:shd w:val="clear" w:color="auto" w:fill="F3F5F8"/><w:ind w:left="284" w:right="284"/>'
                   '<w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/><w:jc w:val="left"/>',
                   f'<w:rFonts w:ascii="{MONO}" w:hAnsi="{MONO}" w:cs="{MONO}"/><w:sz w:val="18"/>')
          + _style("ListParagraph", "List Paragraph", '<w:spacing w:after="60"/><w:ind w:left="720"/>')
          + _style("TOC1", "toc 1", '<w:spacing w:before="120" w:after="40" w:line="240" w:lineRule="auto"/><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="8656"/></w:tabs>', '<w:b/>')
          + _style("TOC2", "toc 2", '<w:ind w:left="240"/><w:spacing w:after="20" w:line="240" w:lineRule="auto"/><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="8656"/></w:tabs>')
          + _style("TOC3", "toc 3", '<w:ind w:left="480"/><w:spacing w:after="20" w:line="240" w:lineRule="auto"/><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="8656"/></w:tabs>', '<w:sz w:val="22"/>')
          + _style("TableofFigures", "table of figures", '<w:spacing w:after="20" w:line="240" w:lineRule="auto"/><w:tabs><w:tab w:val="right" w:leader="dot" w:pos="8656"/></w:tabs>', '<w:sz w:val="22"/>')
          + '<w:style w:type="character" w:styleId="Hyperlink"><w:name w:val="Hyperlink"/><w:rPr><w:color w:val="0563C1"/></w:rPr></w:style>'
          + "</w:styles>")
