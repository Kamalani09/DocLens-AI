"""Per-document text layout and conservative geometry extraction."""
from collections import defaultdict
from contextlib import nullcontext
from types import SimpleNamespace
import re
import pymupdf as pdf

class PageText:
    def __init__(self,page):
        self.number=page.number
        self.rect=page.rect
        tp=page.get_textpage()
        self.text=tp.extractText()
        self.blocks=tp.extractDICT()['blocks']
    def get_text(self,kind='text',flags=None,sort=False):
        if kind=='text': return self.text
        return {'blocks':sorted(self.blocks,key=lambda b:(b['bbox'][3],b['bbox'][0])) if sort else self.blocks}

class Layout(list):
    needs_pass=False

def layout(raw):
    with pdf.open(stream=raw,filetype='pdf') as doc:
        return Layout(PageText(page) for page in doc)

def open_layout(source):
    if isinstance(source,Layout): return nullcontext(source)
    return pdf.open(stream=source,filetype='pdf')

def aligned_tables(page,words):
    """Require stable columns, wide gutters and repeated numeric data."""
    lines=defaultdict(list)
    for w in words:
        lines[round(w[1],1)].append(w)
    result=[]
    group=[]
    def finish():
        if len(group)<3: return
        cells=[[' '.join(w[4] for w in cell) for cell in row] for row in group]
        if not any(re.search('[a-zA-Z]',s) for s in cells[0]): return
        if not all(any(re.fullmatch(r'[$₹€£]?-?\d[\d,.]*%?',s) for s in row[1:]) for row in cells[1:]): return
        box=pdf.Rect(group[0][0][0][:4])
        for row in group:
            for cell in row:
                for w in cell: box.include_rect(w[:4])
        result.append((cells,box))
    for y,items in sorted(lines.items()):
        row=[]
        for w in sorted(items):
            if not row or w[0]-row[-1][-1][2]>15: row.append([])
            row[-1].append(w)
        if group and (len(group[0])!=len(row) or y-group[-1][0][0][1]>46 or
                      any(abs(c[0][0]-d[0][0])>5 for c,d in zip(group[0],row))):
            finish()
            group=[]
        if len(row)>=2: group.append(row)
    finish()
    return result

def regions(p,drawings,text):
    from grid import ruled_tables
    # Separate axis-aligned strokes from filled shapes and curved chart paths.
    strokes=[]
    for d in drawings:
        if d['type']!='s': continue
        for item in d['items']:
            if item[0]!='l': continue
            r=pdf.Rect(item[1],item[2]).normalize()
            if r.width<1 or r.height<1:
                strokes.append(dict(type='s',items=[item],rect=r))
    # Ignore page backgrounds, sidebar fills and tiny decorative paths on text pages.
    if text.strip():
        drawings=[d for d in drawings if d['type']!='f' or (
            max(d['rect'].width,d['rect'].height)>16 and
            d['rect'].height<p.rect.height*.9 and d['rect'].width<p.rect.width*.95)]
    grids=ruled_tables(p,strokes) if strokes else []
    if not grids and len(strokes)>=12 and not any(d['rect'].height>1 for d in strokes):
        grids=segmented_tables(p,strokes)
    if not grids and (len(strokes)>=3 or sum(d['items'][0][0]=='re' and d['rect'].height>1 and d['rect'].width>1 for d in drawings if d['items'])>=4):
        # Avoid native Windows crashes in the optional ONNX layout pass.
        grids=[(t.extract(),t.bbox) for t in p.find_tables(use_layout=False).tables if t.row_count>=2 and t.col_count>=2]
    if text.strip() and not grids and not drawings:
        grids=aligned_tables(p,p.get_text('words'))
    boxes=[pdf.Rect(a['bbox']) for a in p.get_image_info() if min(a['width'],a['height'])>=40]
    if not text.strip():
        return grids,[(p.rect,None)] if boxes or drawings else []
    pictures=[(box,None) for box in boxes]
    shapes=[d['rect'] for d in drawings if d['rect'].width>=4 and d['rect'].height>=4 and
            not any(d['rect'] in pdf.Rect(bounds)+(-2,-2,2,2) for _,bounds in grids)]
    shapes=[s for s in shapes if not any(s.intersects(b) and (s & b).get_area()>.8*s.get_area() for b in boxes)]
    if len(shapes)>=2 or (not boxes and not grids and (shapes or len(strokes)>3)):
        box=pdf.Rect(shapes[0]) if shapes else pdf.Rect(p.rect)
        for shape in shapes[1:]: box.include_rect(shape)
        crop=pdf.Rect(0,box.y0-45,p.rect.width,box.y1+24)&p.rect
        for _,bounds in grids:
            table=pdf.Rect(bounds)
            if table.y1<=box.y0: crop.y0=max(crop.y0,table.y1)
            if table.y0>=box.y1: crop.y1=min(crop.y1,table.y0)
        labels=p.get_text(clip=crop).strip()
        if crop.width>0 and crop.height>0:
            pictures.append((crop,labels or None))
    return grids,pictures


def segmented_tables(page,strokes):
    """Financial exports often draw one horizontal segment per cell, without verticals."""
    from bisect import bisect_right
    from collections import Counter
    lines=defaultdict(list)
    for d in strokes:
        r=d['rect']
        if r.height<.2 and r.width>1 and 0<r.y0<page.rect.height:
            lines[round(r.y0,1)].append(r)
    groups=[]
    for y,row in sorted(lines.items()):
        if len(row)<3: continue
        row.sort(key=lambda r:r.x0)
        if any(abs(l.x1-r.x0)>1 for l,r in zip(row,row[1:])):
            return []
        xs=tuple([round(row[0].x0,1)]+[round(r.x1,1) for r in row])
        if not groups or y-groups[-1][-1][0]>40:
            groups.append([])
        if not groups[-1] or y-groups[-1][-1][0]>=5:
            groups[-1].append((y,xs))
    result=[]
    for group in groups:
        if len(group)<4: return []
        xs,count=Counter(x for _,x in group).most_common(1)[0]
        if count<len(group)-1: return []
        ys=[y for y,_ in group]
        box=pdf.Rect(xs[0],ys[0],xs[-1],ys[-1])
        rows=[['']*(len(xs)-1) for _ in ys[1:]]
        for x,y,r,b,s,*_ in page.get_text('words',clip=box):
            i=bisect_right(ys,(y+b)/2)-1
            j=bisect_right(xs,(x+r)/2)-1
            if not (0<=i<len(rows) and 0<=j<len(xs)-1): return []
            rows[i][j]=(rows[i][j]+' '+s).strip()
        if any(not any(row) for row in rows) or not all(row[0] for row in rows[1:]):
            return []
        if not any(re.search(r'\d',c) for c in rows[0][1:]): return []
        result.append((rows,box))
    return result

