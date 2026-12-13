from pathlib import Path
from html import escape
from docx import Document
from docx.text.paragraph import Paragraph as DocParagraph
from docx.table import Table as DocTable
from docx.oxml.ns import qn
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, LongTable, PageBreak, KeepTogether
from reportlab.pdfgen import canvas

src = Path(r'C:\Users\Administrator\Documents\BIO-ACOUSTIC-REPORTS\BIO_ACOUSTIC_2_0_System_and_Product_Direction_20261129.docx')
out = Path(r'C:\Users\Administrator\Documents\BIO-ACOUSTIC-REPORTS\BIO_ACOUSTIC_2_0_System_and_Product_Direction_20261129.pdf')
fontroot = Path(r'C:\Windows\Fonts')
pdfmetrics.registerFont(TTFont('ArialBA', str(fontroot / 'arial.ttf')))
pdfmetrics.registerFont(TTFont('ArialBA-Bold', str(fontroot / 'arialbd.ttf')))
pdfmetrics.registerFont(TTFont('ArialBA-Italic', str(fontroot / 'ariali.ttf')))
pdfmetrics.registerFont(TTFont('ArialBA-BoldItalic', str(fontroot / 'arialbi.ttf')))
pdfmetrics.registerFontFamily('ArialBA', normal='ArialBA', bold='ArialBA-Bold', italic='ArialBA-Italic', boldItalic='ArialBA-BoldItalic')

NAVY = colors.HexColor('#17365D')
BLUE = colors.HexColor('#246A9A')
LIGHT_BLUE = colors.HexColor('#EAF2F8')
PALE = colors.HexColor('#F3F6F8')
GRID = colors.HexColor('#CFD8E0')
TEXT = colors.HexColor('#24313C')
MUTED = colors.HexColor('#62717D')

styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='CoverTitleBA', parent=styles['Title'], fontName='ArialBA-Bold', fontSize=25, leading=30, textColor=NAVY, alignment=TA_LEFT, spaceAfter=8))
styles.add(ParagraphStyle(name='SubtitleBA', parent=styles['Normal'], fontName='ArialBA', fontSize=13, leading=18, textColor=BLUE, spaceAfter=8))
styles.add(ParagraphStyle(name='MetaBA', parent=styles['Normal'], fontName='ArialBA', fontSize=9, leading=13, textColor=MUTED, spaceAfter=15))
styles.add(ParagraphStyle(name='H1BA', parent=styles['Heading1'], fontName='ArialBA-Bold', fontSize=16, leading=20, textColor=NAVY, spaceBefore=13, spaceAfter=7, keepWithNext=True))
styles.add(ParagraphStyle(name='H2BA', parent=styles['Heading2'], fontName='ArialBA-Bold', fontSize=12, leading=15, textColor=BLUE, spaceBefore=9, spaceAfter=5, keepWithNext=True))
styles.add(ParagraphStyle(name='BodyBA', parent=styles['BodyText'], fontName='ArialBA', fontSize=9.1, leading=13.4, textColor=TEXT, alignment=TA_LEFT, spaceAfter=6, allowWidows=0, allowOrphans=0))
styles.add(ParagraphStyle(name='BulletBA', parent=styles['BodyBA'], leftIndent=14, firstLineIndent=-9, bulletIndent=0, spaceAfter=4))
styles.add(ParagraphStyle(name='TableCellBA', parent=styles['BodyText'], fontName='ArialBA', fontSize=7.5, leading=10.1, textColor=TEXT, spaceAfter=0, allowWidows=0, allowOrphans=0))
styles.add(ParagraphStyle(name='TableHeadBA', parent=styles['TableCellBA'], fontName='ArialBA-Bold', textColor=colors.white))
styles.add(ParagraphStyle(name='CalloutBA', parent=styles['BodyBA'], fontName='ArialBA-Bold', textColor=NAVY, spaceAfter=0))


def clean(s):
    return s.replace('\u2011', '-').replace('\u2013', '-').replace('\u2014', '-').replace('\u2212', '-')

def rich_paragraph(p, style):
    chunks = []
    for run in p.runs:
        t = escape(clean(run.text)).replace('\n', '<br/>')
        if not t:
            continue
        if run.bold and run.italic:
            t = '<b><i>' + t + '</i></b>'
        elif run.bold:
            t = '<b>' + t + '</b>'
        elif run.italic:
            t = '<i>' + t + '</i>'
        chunks.append(t)
    text = ''.join(chunks) if chunks else escape(clean(p.text)).replace('\n', '<br/>')
    return Paragraph(text, style)

def has_shading(p):
    ppr = p._p.pPr
    if ppr is None:
        return False
    return ppr.find(qn('w:shd')) is not None

def cell_text(cell, header=False):
    text = escape(clean(cell.text)).replace('\n', '<br/>')
    return Paragraph(text, styles['TableHeadBA' if header else 'TableCellBA'])

def make_table(tab):
    ncols = len(tab.columns)
    data = []
    for ridx, row in enumerate(tab.rows):
        data.append([cell_text(c, ridx == 0) for c in row.cells])
    avail = A4[0] - 2 * 42
    if ncols == 3:
        widths = [avail * 0.205, avail * 0.405, avail * 0.390]
    elif ncols == 2:
        widths = [avail * 0.245, avail * 0.755]
    else:
        widths = [avail / ncols] * ncols
    t = LongTable(data, colWidths=widths, repeatRows=1, hAlign='LEFT', splitByRow=1, spaceBefore=3, spaceAfter=11)
    cmds = [
        ('BACKGROUND', (0, 0), (-1, 0), NAVY),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'),
        ('GRID', (0, 0), (-1, -1), 0.45, GRID),
        ('LEFTPADDING', (0, 0), (-1, -1), 6),
        ('RIGHTPADDING', (0, 0), (-1, -1), 6),
        ('TOPPADDING', (0, 0), (-1, -1), 5),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
        ('BACKGROUND', (0, 1), (-1, -1), colors.white),
    ]
    for r in range(2, len(data), 2):
        cmds.append(('BACKGROUND', (0, r), (-1, r), PALE))
    if ncols > 1:
        cmds.append(('TEXTCOLOR', (0, 1), (0, -1), NAVY))
    t.setStyle(cmds)
    return t

class NumberedCanvas(canvas.Canvas):
    def __init__(self, *args, **kwargs):
        canvas.Canvas.__init__(self, *args, **kwargs)
        self._saved_page_states = []
    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()
    def save(self):
        page_count = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self.draw_page_number(page_count)
            canvas.Canvas.showPage(self)
        canvas.Canvas.save(self)
    def draw_page_number(self, page_count):
        w, h = A4
        self.saveState()
        self.setStrokeColor(GRID)
        self.setLineWidth(0.5)
        self.line(42, 31, w - 42, 31)
        self.setFont('ArialBA', 7.5)
        self.setFillColor(MUTED)
        self.drawString(42, 19, 'BIO-ACOUSTIC 2.0  |  Bao cao he thong va dinh huong san pham')
        self.drawRightString(w - 42, 19, f'Trang {self._pageNumber}/{page_count}')
        self.restoreState()

def on_page(c, doc):
    if doc.page == 1:
        return
    w, h = A4
    c.saveState()
    c.setFont('ArialBA-Bold', 7.5)
    c.setFillColor(MUTED)
    c.drawString(42, h - 24, 'BIO-ACOUSTIC 2.0')
    c.setStrokeColor(GRID)
    c.setLineWidth(0.5)
    c.line(42, h - 29, w - 42, h - 29)
    c.restoreState()

doc = Document(str(src))
para_map = {id(p._p): p for p in doc.paragraphs}
table_map = {id(t._tbl): t for t in doc.tables}
story = []
body = doc.element.body
for child in body.iterchildren():
    key = id(child)
    if key in para_map:
        p = para_map[key]
        text = p.text.strip()
        if not text:
            continue
        st = p.style.name
        if st == 'Title':
            story.append(rich_paragraph(p, styles['CoverTitleBA']))
        elif st in ('Subtitle',):
            story.append(rich_paragraph(p, styles['SubtitleBA']))
        elif st.startswith('Heading 1'):
            story.append(rich_paragraph(p, styles['H1BA']))
        elif st.startswith('Heading 2'):
            story.append(rich_paragraph(p, styles['H2BA']))
        elif st.startswith('List Bullet') or st.startswith('List Number'):
            raw = rich_paragraph(p, styles['BulletBA'])
            story.append(Paragraph('&bull; ' + raw.text, styles['BulletBA']))
        elif has_shading(p):
            cp = rich_paragraph(p, styles['CalloutBA'])
            box = Table([[cp]], colWidths=[A4[0] - 84], hAlign='LEFT')
            box.setStyle([('BACKGROUND', (0,0),(-1,-1), LIGHT_BLUE), ('BOX',(0,0),(-1,-1),0.6,BLUE), ('LEFTPADDING',(0,0),(-1,-1),9), ('RIGHTPADDING',(0,0),(-1,-1),9), ('TOPPADDING',(0,0),(-1,-1),7), ('BOTTOMPADDING',(0,0),(-1,-1),7)])
            story.extend([box, Spacer(1, 7)])
        else:
            story.append(rich_paragraph(p, styles['BodyBA']))
    elif key in table_map:
        story.append(make_table(table_map[key]))
    elif child.tag == qn('w:sectPr'):
        continue

pdf = SimpleDocTemplate(str(out), pagesize=A4, rightMargin=42, leftMargin=42, topMargin=43, bottomMargin=43, title='BIO-ACOUSTIC 2.0 - He thong va huong san pham', author='BIO-ACOUSTIC project report', subject='Kien truc, tinh trang va lo trinh')
pdf.build(story, onFirstPage=on_page, onLaterPages=on_page, canvasmaker=NumberedCanvas)
print(out)
print(out.stat().st_size)
