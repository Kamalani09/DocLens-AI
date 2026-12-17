"""Conservative table planning. MiniLM proposes a route, source cells supply numbers."""
import re, csv, io
from decimal import Decimal as D
from functools import lru_cache
import numpy as np
from core import encoder

INTENTS={
    'max':'highest largest maximum biggest greatest top most expensive peak winner',
    'min':'lowest smallest minimum least cheapest bottom fewest',
    'sum':'sum total combined aggregate altogether overall cumulative',
    'mean':'mean average avg',
    'diff':'difference gap minus subtract',
    'growth':'percentage increase growth change rise decline',
}
EXAMPLES=[
    ('max','Which category had the largest amount?'),
    ('max','Who came out on top with the most points?'),
    ('min','Which was the smallest value?'),
    ('min','Who recorded the fewest units?'),
    ('sum','Add everything together to get the grand total.'),
    ('mean','Calculate the average across all entries.'),
    ('diff','What is the absolute gap between two figures?'),
    ('growth','What was the percentage change from one year to the next?'),
    ('other','Explain this document and summarize its key findings.'),
    ('other','What is the value of this item?'),
]

@lru_cache(maxsize=1)
def prototypes():
    return np.asarray(encoder()([x[1] for x in EXAMPLES]))

def semantic_intent(q):
    scores=prototypes() @ np.asarray(encoder()([q])[0])
    best={}
    for (intent,_),score in zip(EXAMPLES,scores):
        best[intent]=max(float(score),best.get(intent,-1))
    (label,score),(_,runner)=sorted(best.items(),key=lambda x:-x[1])[:2]
    return label if score>=.53 and score-runner>=.09 else 'other'

def words(s):
    aliases={'spend':'expense','spent':'expense','spending':'expense','expenditure':'expense',
             'score':'mark','hr':'hour','hrs':'hour','outlay':'expense','month':'monthly'}
    return {aliases.get(w,w) for w in (x.removesuffix('s') for x in re.findall('[a-z0-9]+',s.lower()))}

def operation(q):
    w=set(re.findall('[a-z]+',q.lower()))
    if w & {'except','exclude','excluding','without','ignore','below','above','unless','median','second','not','why','predict','forecast'}:
        return 'other'
    labels={name for name,terms in INTENTS.items() if w.intersection(terms.split())}
    if 'growth' in labels and not ('%' in q or w & {'percent','percentage','growth'}):
        labels.remove('growth')
        labels.add('diff')
    if 'growth' in labels and 'diff' in labels:
        return 'other'
    if len(labels)==1:
        return labels.pop()
    return 'other' if labels else None

def numeric(cell):
    v=cell.strip().strip(' $₹€£').strip()
    if not re.fullmatch(r'-?(?:\d{1,16}|\d{1,3}(?:,\d{3})+)(?:\.\d{1,8})?%?',v):
        return None
    return D(v.rstrip('%').replace(',',''))

def fmt(v):
    return f'{v:,.2f}'.rstrip('0').rstrip('.') if v!=int(v) else f'{int(v):,}'

def analyze(parts,q,intent):
    if intent not in INTENTS:
        return
    terms=words(q)
    candidates=[]
    for p in parts:
        if p.kind!='Table':
            continue
        rows=list(csv.reader(io.StringIO(p.body)))
        if len(rows)<2:
            continue
        for i,row in enumerate(rows[:3]):
            if sum(bool(re.fullmatch(r'(?:19|20)\d\d',v.strip())) for v in row[1:])>=2:
                rows=rows[i:]
                break
        header=rows[0]
        data=[row for row in rows[1:] if row and row[0].strip().lower() not in
              ('total','grand total','average','mean','subtotal')]
        if not data or any(len(r)!=len(header) or not r[0].strip() for r in data):
            continue
        title=words(p.title)-{'table'}
        periods={x for x in terms if x.isdigit() or x in 'january february march april may june july august september october november december'.split()}
        if not periods <= (words(' '.join(header)) | title):
            continue
        selected=[r for r in data if words(r[0]) and words(r[0])<=terms]
        columns=[(j,h) for j,h in enumerate(header) if j and h.strip()]
        explicit=[(j,h) for j,h in columns if words(h)&terms]
        if intent in ('growth','diff'):
            if len(selected)!=1 or len(explicit)!=2:
                continue
            r=selected[0]
            if not all(re.search(r'\b'+re.escape(h)+r'\b',q,re.I) for _,h in explicit):
                continue
            (j,h),(k,g)=sorted(explicit,key=lambda t:q.lower().index(t[1].lower()))
            a,b=map(numeric,(r[j],r[k]))
            if a is None or b is None or '%' in r[j]+r[k]:
                continue
            if intent=='growth':
                if a<=0 or not re.search(r'\b(from|to)\b',q,re.I):
                    continue
                result=fmt((b-a)*100/a)+'%'
                equation=f'({fmt(b)} − {fmt(a)}) ÷ {fmt(a)} × 100'
            else:
                result=fmt(abs(b-a))
                equation=f'|{fmt(b)} − {fmt(a)}|'
            candidates.append((f'{r[0]} · {h} → {g}',result,equation,p))
            continue
        if intent in ('sum','mean') and any(re.search(r'(?i)^(grand total|total|average|mean)$',r[0].strip()) and
                (r[0].strip().lower() in ('total','grand total'))==(intent=='sum') for r in rows[1:] if r):
            # Explicit summary rows must pass the independent reconciliation check.
            continue
        if selected or any(re.search(r'\b(?:subtotal|total|average|mean)\b',r[0],re.I) for r in data):
            continue
        for j,h in explicit or columns:
            if not explicit and (not title.intersection(terms) or re.search('out of|share|percent|%',h,re.I)):
                continue
            vals=[numeric(r[j]) for r in data]
            if len(vals)<2 or None in vals or len({r[j].strip().endswith('%') for r in data})>1:
                continue
            percent=data[0][j].strip().endswith('%')
            if percent and intent=='sum':
                continue
            unit='₹' if re.search(r'\brs\b|₹|\binr\b',h,re.I) else ''
            suffix='%' if percent else ''
            if intent in ('max','min'):
                value=(max if intent=='max' else min)(vals)
                label=', '.join(r[0] for r,v in zip(data,vals) if v==value)
                equation=f'{intent.upper()} · {len(vals)} rows · {h}'
            else:
                value=sum(vals)
                label=h
                equation=' + '.join(map(fmt,vals)) if len(vals)<=10 else f'Sum of {len(vals)} rows'
                if intent=='mean':
                    value/=len(vals)
                    equation=f'({equation}) ÷ {len(vals)}'
            candidates.append((label,unit+fmt(value)+suffix,equation,p))
    if len(candidates)==1:
        label,result,eq,p=candidates[0]
        return f'{label}\n{result}\n{eq}',[p]


def category_value(parts,q):
    """Match one expense-style row, treating 'total' as context, not a filter."""
    query=words(q)
    neutral=words('what is was the how much did i we on for in from of out total per my our to show me give please accounted account by toward go went amount money rupee rs share percentage percent')
    want_share=bool(query & {'share','percent','percentage'} or '%' in q)
    matches=[]
    for p in parts:
        if p.kind!='Table':
            continue
        rows=list(csv.reader(io.StringIO(p.body)))
        if len(rows)<3 or not rows[0]:
            continue
        head=rows[0]
        amounts=[i for i,h in enumerate(head) if i and words(h)&{'amount','expense','cost','price','value'}]
        shares=[i for i,h in enumerate(head) if i and (words(h)&{'share','percent','percentage'} or '%' in h)]
        if len(amounts)!=1 or len(shares)>1:
            continue
        col=amounts[0]
        context=words(p.title+' '+head[0]+' '+head[col])-{'table'}
        if not (query-neutral):
            continue
        selected=[]
        for row in rows[1:]:
            if not row or not row[0].strip() or row[0].strip().lower() in {'total','grand total','subtotal','average'}:
                continue
            names=words(row[0])
            if names and names<=query:
                selected.append(row)
        if len(selected)!=1:
            continue
        row=selected[0]
        if query-(neutral|context|words(row[0])) or len(row)!=len(head):
            continue
        value=numeric(row[col])
        if value is None or row[col].endswith('%'):
            continue
        prefix='₹' if re.search(r'\b(?:rs|inr)\b|₹',head[col],re.I) else ''
        amount=prefix+row[col].strip().removeprefix(prefix) if prefix else row[col].strip()
        share=''
        if shares:
            raw=row[shares[0]].strip()
            n=numeric(raw)
            if n is not None and raw.endswith('%'):
                share=fmt(n)+'%'
        total=''
        if rows[-1][0].strip().lower() in {'total','grand total'} and all(len(r)==len(head) for r in rows[1:]):
            values=[numeric(r[col]) for r in rows[1:]]
            if None not in values and sum(values[:-1])==values[-1] and values[-1]>0:
                total=prefix+fmt(values[-1])
                ratio=value*100/values[-1]
                if share and abs(ratio-numeric(share))>D('0.5'):
                    continue
                if not share:
                    share=fmt(ratio)+'%'
        if want_share and not share:
            continue
        detail=amount if want_share else share
        if total:
            detail=(detail+' of '+total) if detail else 'Total '+total
        matches.append((f'Row | {row[0].strip()}\n{share if want_share else amount}\n{detail}',p))
    if len(matches)==1:
        return matches[0]

