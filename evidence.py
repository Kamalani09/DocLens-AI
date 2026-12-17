"""Answer from short, source-bound passages and explicit row/column intersections."""
import re, csv, io
from core import Part
from functools import lru_cache

STOP=set('a an the of in for is was are were does did do on this that with to and it be can you i what when where how who which from about list show tell me give has have had long many much at by please their her his our they under document pdf report applicant candidate'.split())

def terms(text):
    def norm(w):
        if w.endswith('ies') and len(w)>4: return w[:-3]+'y'
        if w.endswith('s') and len(w)>3 and not w.endswith('ss'): return w[:-1]
        return w
    return {norm(w) for w in re.findall(r'[^\W_]+',text.casefold()) if w not in STOP}

def row_match(parts,q):
    keys=terms(q)-{'record','recorded','figure','number','unit','value','amount','table','column','row'}
    if len(keys)<2: return
    matches=[]
    for p in parts:
        if p.kind!='Table': continue
        rows=list(csv.reader(io.StringIO(p.body)))
        if len(rows)<2: continue
        head=rows[0]
        for r in rows[1:]:
            if not r or len(r)!=len(head): continue
            row=terms(r[0])
            if not row or not row<=keys: continue
            for h,v in zip(head[1:],r[1:]):
                col=terms(h)
                if col and col<=keys and keys<=(row|col|terms(p.title)) and v.strip():
                    matches.append((f'Row | {r[0]} / {h}\n{v.strip()}\n{p.title}',[p]))
    if len(matches)==1: return matches[0]
    if len(matches)>1:
        return 'No unique labelled value.',[part for _,refs in matches[:3] for part in refs]

def distinct_sources(parts):
    """Ignore figure lines already present in native text on the same page."""
    from dataclasses import replace
    pages={}
    for p in parts:
        if p.kind=='Text':
            pages.setdefault(p.page,[]).append(p.body)
    native={n:' '+' '.join(' '.join(lines).split())+' ' for n,lines in pages.items()}
    for p in parts:
        if p.kind=='Figure' and p.page in native and not re.search(r'(?m)^.*[A-Za-z].*\s\d[\d,.]*%?\s*$', p.body):
            lines=[line for line in p.body.splitlines()
                   if ' '+' '.join(line.split())+' ' not in native[p.page]]
            if not lines: continue
            p=replace(p,body=chr(10).join(lines))
        yield p

def passages(parts):
    for p in distinct_sources(parts):
        if p.kind not in ('Text','Figure','Scan'): continue
        lines=[v.strip() for v in p.body.splitlines() if v.strip()]
        for i,line in enumerate(lines):
            for s in re.split(r'(?<=[.!?])\s+(?=[A-Z0-9])',line):
                if len(s)<4: continue
                yield s,terms(s),p,terms(lines[0]) if i and p.kind!='Text' else set()

def excerpt(records,q):
    keys=terms(q)
    if not keys: return
    ranked=[]
    for s,w,p,context in records:
        common=keys&w
        if not common or len(s)>900: continue
        missing=keys-w-context
        if missing: continue
        if len(keys)==1 and len(w)>24: continue
        if len(w-common)==0 and not re.search(r'\d',s): continue
        if q.lower().startswith(('when','how long')) and not re.search(r'\d|day|week|year|month|hour|minute|morning|night|noon',s,re.I): continue
        ranked.append((len(common),s,p))
    if not ranked: return
    best=max(x[0] for x in ranked)
    found={}
    for score,s,p in ranked:
        if score==best: found.setdefault(s,(p.page,p))
    if len(found)>4: return
    refs=[]
    for s,(page,p) in found.items():
        refs.append(Part(page,'Excerpt',s,p.image,title=p.kind))
    return '\n'.join(found),refs

