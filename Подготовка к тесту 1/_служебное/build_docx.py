from pathlib import Path
import re
from copy import deepcopy
from docx import Document
from docx.shared import Cm, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT

work=Path(__file__).parent
base=work.parent
doc=Document()
sec=doc.sections[0]
sec.page_width=Cm(21);sec.page_height=Cm(29.7)
sec.top_margin=Cm(1.8);sec.bottom_margin=Cm(1.8)
sec.left_margin=Cm(1.9);sec.right_margin=Cm(1.9)
for name in ['Normal','Title','Heading 1','Heading 2','Heading 3']:
    s=doc.styles[name];s.font.name='Calibri';s.font.color.rgb=RGBColor(0,0,0)
    s.font.size=Pt(11 if name=='Normal' else {'Title':24,'Heading 1':16,'Heading 2':12,'Heading 3':11}[name])
    s.paragraph_format.space_after=Pt(6)
    if name!='Normal':s.paragraph_format.keep_with_next=True
doc.styles['Normal'].paragraph_format.line_spacing=1.08
# Remove inherited theme colors, fonts and the default Title bottom border.
for s in doc.styles:
    if s.element.find(qn('w:rPr')) is not None:
        for rf in s.element.findall('.//' + qn('w:rFonts')):
            for a in list(rf.attrib):
                if 'theme' in a.lower():del rf.attrib[a]
    if s.name.startswith(('Heading','Title')):
        s.font.color.rgb=RGBColor(0,0,0)
    for border in s.element.findall('.//' + qn('w:pBdr')):
        border.getparent().remove(border)
for name in ['Heading 1','Heading 2','Heading 3']:
    doc.styles[name].paragraph_format.space_before=Pt(13)
code=doc.styles.add_style('Study Code',1)
code.font.name='Consolas';code.font.size=Pt(8.5)
code.paragraph_format.space_after=Pt(0)
code.paragraph_format.line_spacing=1

def m(tag,*kids,**attrs):
    e=OxmlElement('m:'+tag)
    for k,v in attrs.items():e.set(qn('m:'+k),v)
    for c in kids:e.append(deepcopy(c))
    return e
def r(text):
    e=m('r');pr=OxmlElement('w:rPr');fonts=OxmlElement('w:rFonts')
    for k in ['ascii','hAnsi']:fonts.set(qn('w:'+k),'Cambria Math')
    pr.append(fonts);size=OxmlElement('w:sz');size.set(qn('w:val'),'22');pr.append(size);e.append(pr)
    t=m('t');t.set(qn('xml:space'),'preserve');t.text=text;e.append(t);return e
def seq(*parts):return [r(x) if isinstance(x,str) else x for x in parts]
def sub(x,i):return m('sSub',m('e',*seq(x)),m('sub',*seq(i)))
def sup(x,i):return m('sSup',m('e',*seq(x)),m('sup',*seq(i)))
def frac(a,b):return m('f',m('num',*seq(*a) if isinstance(a,list) else seq(a)),m('den',*seq(*b) if isinstance(b,list) else seq(b)))
def sqrt(*x):return m('rad',m('radPr',m('degHide',val='1')),m('deg'),m('e',*seq(*x)))
def summand(expr,low='n=1',high='B'):
    return m('nary',m('naryPr',m('chr',val='∑'),m('limLoc',val='undOvr')),m('sub',r(low)),m('sup',r(high)),m('e',*seq(*expr)))
def equation(nodes,paragraph=None):
    p=paragraph or doc.add_paragraph()
    p.alignment=WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before=Pt(6);p.paragraph_format.space_after=Pt(8)
    p.paragraph_format.keep_together=True
    p._p.append(m('oMathPara',m('oMath',*seq(*nodes))))
    return p

displays=[
 [seq(sub('θ','t+1'),' = ',sub('θ','t'),' − η ',sub('∇','θ'),'L')],
 [seq('X ∈ ',sup('ℝ','B×d'),',    W ∈ ',sup('ℝ','h×d'),',    b ∈ ',sup('ℝ','h')),
  seq('Z = X',sup('W','T'),' + b ∈ ',sup('ℝ','B×h'))],
 [seq(sub('W','2'),'(',sub('W','1'),'x + ',sub('b','1'),') + ',sub('b','2'),' = (',sub('W','2'),sub('W','1'),')x + (',sub('W','2'),sub('b','1'),' + ',sub('b','2'),')')],
 [seq(frac('∂L','∂X'),' = GW,    ',frac('∂L','∂W'),' = ',sup('G','T'),'X,    ',frac('∂L','∂b'),' = ',summand([sub('G','n,:')]))],
 [seq(sub('p','k'),' = ',frac([sup('e',sub('z','k'))],[summand([sup('e',sub('z','j'))],low='j=1',high='C')]))],
 [seq(sub('μ','j'),' = ',frac('1','B'),summand([sub('x','nj')]),',    ',sub('v','j'),' = ',frac('1','B'),summand([sup(r('(xₙⱼ − μⱼ)'),'2')]))],
 [seq(sub('x̂','nj'),' = ',frac([sub('x','nj'),' − ',sub('μ','j')],[sqrt(sub('v','j'),' + ε')])),
  seq(sub('y','nj'),' = ',sub('γ','j'),sub('x̂','nj'),' + ',sub('β','j'))],
 [seq(sub('m','i'),' ∼ Bernoulli(1 − p)'),seq(sub('y','i'),' = ',frac([sub('m','i'),sub('x','i')],'1 − p'),'   в train;    ',sub('y','i'),' = ',sub('x','i'),'   в eval')]
]

def inline(p,text):
    parts=re.split(r'(\*\*.*?\*\*|`[^`]+`|\[[^\]]+\]\(https?://[^)]+\))',text)
    for t in parts:
        if not t:continue
        if t.startswith('**'):
            run=p.add_run(t[2:-2]);run.bold=True
        elif t.startswith('`'):
            run=p.add_run(t[1:-1]);run.font.name='Consolas';run.font.size=Pt(9)
        elif t.startswith('[') and '](' in t:
            match=re.match(r'\[([^\]]+)\]\(([^)]+)\)',t)
            h=OxmlElement('w:hyperlink');h.set(qn('r:id'),p.part.relate_to(match[2],RT.HYPERLINK,is_external=True))
            rr=OxmlElement('w:r');tt=OxmlElement('w:t');tt.text=match[1];rr.append(tt);h.append(rr);p._p.append(h)
        else:p.add_run(t)

activation_math=[
 [seq('σ(x) = ',frac('1',['1 + ',sup('e','−x')])),seq('σ(x)(1 − σ(x))')],
 [seq('tanh(x)'),seq('1 − ',sup('tanh(x)','2'))],
 [seq('max(0,x)'),seq('0 при x<0; 1 при x>0')],
 [seq('x при x≥0; αx иначе'),seq('1 справа; α слева')],
 [seq('xΦ(x)'),seq('Φ(x) + xφ(x)')]
]
def table(lines):
    rows=[[c.strip() for c in line.strip().strip('|').split('|')] for line in lines]
    rows=[rows[0]]+rows[2:]
    n=len(rows[0]);tb=doc.add_table(rows=0,cols=n);tb.autofit=False
    widths=([2.1,4.0,4.4,6.7] if n==4 else [4,5.3,7.9])
    # Fit the 17.2 cm printable width.
    total=sum(widths);widths=[17.2*w/total for w in widths]
    for col,w in zip(tb.columns,widths):col.width=Cm(w)
    for ri,row in enumerate(rows):
        cells=tb.add_row().cells
        for ci,(cell,txt) in enumerate(zip(cells,row)):
            cell.width=Cm(widths[ci]);cell.vertical_alignment=WD_CELL_VERTICAL_ALIGNMENT.CENTER
            pr=cell._tc.get_or_add_tcPr();mar=OxmlElement('w:tcMar')
            for side in ['top','left','bottom','right']:
                node=OxmlElement('w:'+side);node.set(qn('w:w'),'85');node.set(qn('w:type'),'dxa');mar.append(node)
            pr.append(mar)
            p=cell.paragraphs[0];p.paragraph_format.space_after=Pt(3);p.paragraph_format.space_before=Pt(3)
            if n==4 and ri>0 and ci in [1,2] and rows[0][0]=='Функция':
                equation(activation_math[ri-1][ci-1],p)
                for size in p._p.findall('.//' + qn('w:sz')):size.set(qn('w:val'),'20')
            else:inline(p,txt)
            for run in p.runs:run.font.size=Pt(9.5)
            if ri==0:
                shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E6EDF3');pr.append(shade)
                for run in p.runs:run.bold=True
            if ri==0 or (n==3 and ci==2 and rows[0][0]=='Этап'):
                if rows[0][0]=='Этап':p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        trpr=tb.rows[-1]._tr.get_or_add_trPr();trpr.append(OxmlElement('w:cantSplit'))
        if ri==0:trpr.append(OxmlElement('w:tblHeader'))
    borders=OxmlElement('w:tblBorders')
    for side in ['top','left','bottom','right','insideH','insideV']:
        e=OxmlElement('w:'+side);e.set(qn('w:val'),'single');e.set(qn('w:sz'),'4');e.set(qn('w:color'),'D9D9D9');borders.append(e)
    tb._tbl.tblPr.append(borders)
    doc.add_paragraph().paragraph_format.space_after=Pt(2)

lines=(work/'docx-source.md').read_text(encoding='utf-8').splitlines()
i=0
while i<len(lines):
    line=lines[i]
    if not line.strip():i+=1;continue
    if line.startswith('# '):
        doc.add_paragraph('Глубинное обучение',style='Title')
        p=doc.add_paragraph('Конспект к тесту 1');p.runs[0].font.size=Pt(15)
        doc.add_paragraph('18 ноября 2026 года')
    elif line.startswith('##'):
        level=2 if line.startswith('###') else 1
        text=re.sub(r'^#+\s*','',line)
        text=re.sub(r'^\d+\.\s*','',text)
        text=text.replace(':','').replace(',','').replace('—','').replace('  ',' ')
        doc.add_heading(text,level)
    elif re.match(r'\[\[EQ:\d+\]\]',line):
        idx=int(re.search(r'\d+',line)[0])
        for nodes in displays[idx]:equation(nodes)
    elif line.startswith('```'):
        lang=line[3:];block=[];i+=1
        while i<len(lines) and not lines[i].startswith('```'):block.append(lines[i]);i+=1
        if lang=='text':
            arch=[['Этап','Форма выхода','Параметров'],['Вход','(B, 1, 28, 28)','0'],['Flatten','(B, 784)','0'],['Linear 784 → 100','(B, 100)','78 500'],['ReLU','(B, 100)','0'],['BatchNorm1d 100','(B, 100)','200'],['Dropout 0.2','(B, 100)','0'],['Linear 100 → 10','(B, 10)','1 010'],['Итого','','79 710']]
            table(['| '+' | '.join(row)+' |' for row in [arch[0],['---']*3]+arch[1:]])
        else:
            for j,s in enumerate(block):
                p=doc.add_paragraph(s,style='Study Code')
                p.paragraph_format.keep_with_next=bool(s and j+1<len(block) and block[j+1])
    elif line.startswith('|'):
        block=[]
        while i<len(lines) and lines[i].startswith('|'):block.append(lines[i]);i+=1
        table(block);continue
    else:
        p=doc.add_paragraph()
        if line.startswith('- '):p.style='List Bullet';line=line[2:]
        inline(p,line)
    i+=1

footer=sec.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.RIGHT
run=footer.add_run();field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');run._r.addnext(field)
doc.core_properties.title='Глубинное обучение Конспект к тесту 1'
doc.core_properties.subject='Полносвязные слои Активации BatchNorm Dropout PyTorch'
out=base/'Конспект к тесту.docx';doc.save(out)
# Reopen and verify the OOXML equation structures and preserved content.
from zipfile import ZipFile
from lxml import etree
with ZipFile(out) as z:
    xml=etree.fromstring(z.read('word/document.xml'))
    ns={'m':'http://schemas.openxmlformats.org/officeDocument/2006/math','w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    assert len(xml.findall('.//m:oMath',ns))==21
    assert len(xml.findall('.//m:f',ns))>=8
    assert 'CrossEntropyLoss' in ''.join(xml.itertext())
    assert '\\frac' not in ''.join(xml.itertext())
print(out, 'native equations:',len(xml.findall('.//m:oMath',ns)))
