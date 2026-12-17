"""DocLens V3. Model weights are process shared. Indexes are document scoped."""
import re,time,threading,hashlib
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from grounding import PassageRanker
from runtime_v2 import key

ROOT=Path(__file__).resolve().parent/'models'
pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix='DocLensIndex')

@lru_cache(maxsize=2)
def model(name):
    import onnxruntime as ort
    from tokenizers import Tokenizer
    folder=ROOT/name
    tok=Tokenizer.from_file(str(folder/'tokenizer.json'))
    tok.enable_truncation(max_length=256)
    tok.enable_padding(pad_id=0,pad_token='[PAD]')
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=3
    opts.inter_op_num_threads=1
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    session=ort.InferenceSession(str(folder/'model.onnx'),sess_options=opts,providers=['CPUExecutionProvider'])
    return tok,session

def run(name,texts):
    tok,session=model(name)
    enc=tok.encode_batch(texts)
    arrays={'input_ids':'ids','attention_mask':'attention_mask','token_type_ids':'type_ids'}
    feed={x.name:np.asarray([getattr(e,arrays[x.name]) for e in enc],dtype=np.int64) for x in session.get_inputs()}
    result=session.run(None,feed)[0]
    if name=='cross': return result.reshape(-1)
    v=result[:,0,:] if result.ndim==3 else result
    return v/np.maximum(1e-8,np.linalg.norm(v,axis=1,keepdims=True))

EXAMPLES={
 'person':['Who is the applicant?','Whose resume is this?','What is the full name of this candidate?','Who does this CV belong to?'],
 'education':['Which university did this person attend?','Where did the candidate study?'],
 'skills':['What technical skills does this person have?','List the technologies she knows.'],
 'projects':['Which projects has this candidate built?','Describe their portfolio projects.'],
 'experience':['Where has the candidate worked?','What is their work experience?'],
 'reasoning':['Explain why this happened.','Compare and summarize the main differences.'],
 'numeric':['What is the total amount?','How many items are there?'],
 'fact':['What is the name of this company?','Who wrote the document?','When is the deadline?','What is the name of the project?']}
@lru_cache(maxsize=1)
def prototypes():
    pairs=[(k,q) for k,qs in EXAMPLES.items() for q in qs]
    return [k for k,q in pairs],run('bge',[q for k,q in pairs])

def intent(q,vec):
    labels,m=prototypes()
    scores=m@vec
    best={}
    for k,v in zip(labels,scores):
        best[k]=max(best.get(k,-1),float(v))
    (k,s),(_,r)=sorted(best.items(),key=lambda x:-x[1])[:2]
    if s<.72 or s-r<.035: return 'fact'
    if k=='person' and re.search(r'\b(company|school|university|manager|employer|father|mother|email|project|address|college|phone|supervisor|reference|mentor)\b',q,re.I): return 'fact'
    return k

class SemanticIndex:
    def __init__(self,parts):
        self.rank=PassageRanker(parts)
        self.future=None
        self.lock=threading.Lock()
        self.elapsed=None
        self.source='pending'

    def prepare(self,disk=None):
        with self.lock:
            if self.future is None:
                self.future=pool.submit(self.build,disk)
        return self.future

    def build(self,disk):
        begin=time.perf_counter()
        labels=self.rank.labels
        revision=(ROOT/'bge'/'revision.txt').read_text()
        cache=key('v3-index-1',revision,labels)
        saved=disk.get(cache) if disk else None
        if saved:
            m=np.asarray(saved,dtype=np.float32)
            self.source='disk'
        else:
            if not labels: return None
            if len(labels)>2500: raise ValueError('Large document uses bounded retrieval')
            order=sorted(range(len(labels)),key=lambda i:len(labels[i]))
            batch=[run('bge',[labels[i] for i in order[j:j+12]]) for j in range(0,len(order),12)]
            m=np.concatenate(batch)[np.argsort(order)]
            self.source='memory'
            if disk and len(labels)<1800: disk.put(cache,m.tolist())
        self.elapsed=time.perf_counter()-begin
        return m

    def search(self,q,trace,source=None):
        start=time.perf_counter()
        vec=run('bge',[q])[0]
        kind=intent(q,vec)
        trace.update(intent=kind,router='BGE + BM25 / MiniLM cross-encoder')
        if source is not None and kind in ('person','skills','projects','experience','education'):
            from section_lookup import document_field,named_section,education_source
            result=None
            if kind=='person':
                result=document_field(source,'name')
            elif kind=='education':
                if re.search(r'where|university|college|institution',q,re.I):
                    result=education_source(source,'What is the university name?')
            elif not re.search(r'\b(when|how many|which year|who|why|where|first|last|most|did|does|is there)\b',q,re.I):
                result=named_section(source,'List '+kind)
            if result:
                trace['method']='Semantic field'
                return result,[]
        m=self.prepare().result()
        if m is None: return None,[]
        trace['index_ms']=round(1000*self.elapsed)
        trace['vector_cache']=self.source
        lex=self.rank.bm25(q)
        dense=m@vec
        blend=dense+.09*lex/max(lex.max(),2.)
        ids=np.argsort(-blend)[:10]
        pairs=[(q,self.rank.labels[i]) for i in ids]
        cross=run('cross',pairs)
        order=np.argsort(-(cross+blend[ids]))
        ranked=[self.rank.items[ids[i]] for i in order[:6]]
        trace['rank_seconds']=round(time.perf_counter()-start,4)
        trace['top_logit']=round(float(cross[order[0]]),2)
        trace['retrieved_pages']=[p.page for p in ranked]
        from dataclasses import replace
        p=ranked[0]
        gap=float(cross[order[0]]-cross[order[1]]) if len(order)>1 else 100.
        years=set(re.findall(r'\b(?:19|20)\d{2}\b',q))
        count=bool(re.search(r'\b(how many|number of)\b',q,re.I))
        ok=(p.kind=='Text' and trace['top_logit']>=4 and gap>=2.5 and
            len(p.body.split())>=3 and len(p.body)<420 and
            all(y in p.body for y in years) and
            (not count or re.search(r'\b\d+\b',p.body)) and
            not re.search(r'\b(compare|why|except|not|both|all|summarize|difference|total|average)\b',q,re.I))
        if ok:
            trace['method']='Ranked excerpt'
            return (p.body,[replace(p,kind='Excerpt',title='Ranked source passage')]),ranked
        return None,ranked


def explicit_count(records,question):
    """Extract a noun-bound count only if the requested scope is explicit and unique."""
    from evidence import terms
    from core import Part
    question=question.lower().strip(' ?.!')
    match=re.fullmatch(r'how many ([a-z]{3,}) (?:are |were |get )?(shown|displayed|listed|visible|included|available)(?: (initially|intially|at first|by default))?',question)
    if not match: return
    noun,verb,period=match.groups()
    key=noun.removesuffix('s')
    pattern=r'(?<![\d.,-])([1-9]\d{0,5})\s+(?:matching |available )?'+re.escape(key)+r's?\b'
    values={}
    for s,_,part,_ in records:
        if part.kind!='Text': continue
        hits=re.findall(pattern,s,re.I)
        if not hits: continue
        if re.search(r'\b(not|except|up to|at most|at least|approximately|about|per|between|more than|less than|maximum|minimum)\b',s,re.I):
            return
        if period and not re.search(r'\b(first|initially|initial|by default)\b',s,re.I): continue
        if not period and re.search(r'\b(first|initially|initial|by default)\b',s,re.I): return
        if verb in ('shown','displayed','visible','listed'):
            if not re.search(r'\b(display(?:s|ed)?|show(?:s|n)?|list(?:s|ed)?|visible)\b',s,re.I): continue
        elif verb not in s.lower(): continue
        for value in hits: values[value]=Part(part.page,'Field',s)
    if len(values)==1:
        value,ref=next(iter(values.items()))
        return f'{value} {noun}',[ref]

