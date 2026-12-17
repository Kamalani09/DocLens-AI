import pymupdf as pdf
def simple_grid(page, drawings):
    """Fast path for one fully ruled rectangular table with single-line cells."""
    from bisect import bisect_right
    lines=[]
    for path in drawings:
        if path['type']=='f':
            continue
        if len(path['items'])!=1 or path['items'][0][0]!='l':
            return
        lines.append(tuple(round(v,2) for v in path['rect']))
    xs=sorted({a for a,b,c,d in lines if a==c})
    ys=sorted({b for a,b,c,d in lines if b==d})
    if len(xs)<3 or len(ys)<3 or (len(xs)*len(ys)>5000):
        return
    expected={(x,ys[0],x,ys[-1]) for x in xs}|{(xs[0],y,xs[-1],y) for y in ys}
    if set(lines)!=expected:
        return
    box=pdf.Rect(xs[0],ys[0],xs[-1],ys[-1])
    cells=[[[] for _ in xs[1:]] for _ in ys[1:]]
    for x,y,r,b,w,*_ in page.get_text('words',clip=box):
        i,j=bisect_right(ys,y)-1,bisect_right(xs,x)-1
        if i>=len(cells) or j>=len(xs)-1 or i<0 or j<0 or r>xs[j+1] or b>ys[i+1]:
            return
        cell=cells[i][j]
        if cell and abs(cell[0][1]-y)>1:
            return
        cell.append((x,y,w))
    if all(all(row) for row in cells):
        return ([[ ' '.join(w for _,_,w in sorted(cell)) for cell in row] for row in cells],box)





def ruled_tables(page, drawings):
    """Partition vertically separated grids. Fall back if any group is ambiguous."""
    groups=[]
    end=-1
    for line in sorted((d for d in drawings if d['type']!='f'),key=lambda d:d['rect'].y0):
        if not groups or line['rect'].y0>end+0.1:
            groups.append([])
        groups[-1].append(line)
        end=max(end,line['rect'].y1)
    result=[simple_grid(page,g) for g in groups]
    return result if result and all(result) else []


def summary_request(question):
    import re
    q=question.casefold()
    if re.search(r'\b(?:total|totals|sum|overall|average|mean|avg)\b', q):
        return True
    return bool(re.search(r'\bhow much\b',q) and re.search(r'\b(?:spent|spend|spending|expenditure|expenses)\b',q))


def summary_cell(parts, question):
    import csv, io, re
    from decimal import Decimal
    if not summary_request(question):
        return
    aliases = {
        'expenditure':'expense', 'spending':'expense','spend':'expense','spent':'expense',
        'outlay':'expense','montly':'monthly','score':'mark',
        'hr':'hour','avg':'average','mean':'average','overall':'total','sum':'total',
    }
    def words(s):
        tokens = [w.removesuffix('s') for w in re.findall('[a-z0-9]+',s.lower())]
        return {aliases.get(w,w) for w in tokens}
    q=words(question)
    ops=q & {'total','average'}
    if len(ops)>1:
        return
    average='average' in ops
    terms=q-ops-words('what are was is the amount of for in give me show calculate find how much many all does it add up to did we i please tell can you on')
    candidates=[]
    for part in parts:
        if part.kind!='Table':
            continue
        rows=list(csv.reader(io.StringIO(part.body)))
        if len(rows)<3 or not rows[-1]:
            continue
        label=rows[-1][0].strip().lower()
        if label not in (('average','mean') if average else ('total','grand total')):
            continue
        title=words(getattr(part,'title',''))
        for i,h in enumerate(rows[0][1:],1):
            if not h or re.search(r'percent|share|out of|%|rate|rank',h,re.I):
                continue
            if not terms or not terms <= (title|words(h)):
                continue
            if any(len(r)<=i for r in rows):
                continue
            vals=[r[i].strip() for r in rows[1:]]
            if not all(re.fullmatch(r'-?(?:\d{1,15}|\d{1,3}(?:,\d{3})+)(?:\.\d{1,6})?',v) for v in vals):
                continue
            nums=[Decimal(v.replace(',','')) for v in vals]
            total=sum(nums[:-1])
            if total != nums[-1]*(len(nums)-1 if average else 1):
                continue
            prefix='₹' if re.search(r'\b(?:rs|inr)\b|₹',h,re.I) else ''
            expr=' + '.join(vals[:-1])
            if average:
                expr=f'({expr}) / {len(nums)-1}'
            candidates.append((f'Answer: {prefix}{vals[-1]} [1]\nCalculation: {expr} = {vals[-1]}',part))
    if len(candidates)==1:
        return candidates[0]


