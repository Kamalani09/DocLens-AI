import httpx
import re
import time
from evidence import row_match,passages,excerpt
from layout import layout
from core import Index, ask, lookup
from runtime_v2 import key, doc_key, pack, unpack
from router import operation, semantic_intent, analyze

class DeferredIndex:
    def __init__(self, parts):
        from threading import Lock
        self.parts = parts
        self.lock = Lock()
        self.index = None
        self.records = list(passages(parts))
        self.pages = None
        self.semantic=None

    def prepare_v3(self,disk=None):
        from semantic_v3 import SemanticIndex,ROOT
        if not all((ROOT/name/'model.onnx').exists() for name in ['bge','cross']): return
        with self.lock:
            if self.semantic is None:
                self.semantic=SemanticIndex(self.parts)
            self.semantic.prepare(disk)

    def document(self,raw):
        with self.lock:
            if self.pages is None:
                self.pages=layout(raw)
        return self.pages

    def search(self, question):
        with self.lock:
            if self.index is None:
                self.index = Index(self.parts)
        return self.index.search(question)

    def close(self):
        if self.semantic and self.semantic.future:
            self.semantic.future.cancel()
        if self.index is not None:
            self.index.close()


def quick_answer(index, question, active, trace=None):
    # Use unique structured hits before vector search.
    start = time.perf_counter()
    parts = [p for p in index.parts if p.kind in ('Table', 'Figure', 'Scan')]
    from grid import summary_cell, summary_request
    from router import category_value
    category=category_value(parts,question)
    if category:
        result,source=category
        return result,[source],time.perf_counter()-start
    summary=summary_cell(parts,question)
    if summary:
        result,source=summary
        return result,[source],time.perf_counter()-start
    matches = [(p, lookup(question, [p])) for p in parts]
    hits = [(p, hit) for p, hit in matches if hit]
    if len(hits) == 1:
        part, (value, page, kind) = hits[0]
        if kind == 'Table' or re.fullmatch(r'(?i)how many units for [\w -]+\??', question):
            return f'{value} (page {page}, {kind})', [part], time.perf_counter()-start

    change = re.fullmatch(r'(?i)(?:by how many units|how much) did ([\w -]+?) increase from (\w+) to (\w+)\??(?: show subtraction\.?)?', question)
    if change:
        label, before, after = change.groups()
        import csv
        import io
        candidates = []
        for part in parts:
            if part.kind != 'Table':
                continue
            rows = list(csv.reader(io.StringIO(part.body)))
            header = [s.strip().lower() for s in rows[0]]
            if any(header.count(k.lower()) != 1 for k in (before, after)):
                continue
            for row in rows[1:]:
                if row and len(row)==len(header) and row[0].strip().lower()==label.lower():
                    candidates.append((part,row[header.index(before.lower())],row[header.index(after.lower())]))
        if len(candidates)==1:
            part, a, b = candidates[0]
            if all(re.fullmatch(r'[0-9]{1,16}', v) for v in (a,b)):
                diff = int(b)-int(a)
                units = ' units' if 'units' in question.lower() else ''
                result = f'{abs(diff)}{units} '+('increase' if diff>0 else 'decrease' if diff<0 else 'change')
                return f'Answer: {result} [1]\nCalculation: {b} - {a} = {diff}', [part], time.perf_counter()-start
    direct=row_match(parts,question)
    if direct:
        return (*direct,time.perf_counter()-start)
    intent=operation(question)
    if intent is None or intent=='other':
        records=index.records if hasattr(index,'records') else list(passages(index.parts))
        answer=excerpt(records,question)
        if answer:
            return (*answer,time.perf_counter()-start)
    if intent is None and any(p.kind=='Table' for p in parts) and len(question.split())>=3:
        try:
            intent=semantic_intent(question)
            if trace is not None: trace['router']='MiniLM / '+intent
        except (ImportError, OSError, RuntimeError):
            intent='other'
    computed=analyze(parts,question,intent)
    if computed:
        value,refs=computed
        return 'Computed | '+value,refs,time.perf_counter()-start
    if summary_request(question) or intent in ('max','min','mean','sum','diff','growth'):
        tables=[p for p in parts if p.kind=='Table']
        if tables:
            return 'No unique verified summary.',tables[:3],time.perf_counter()-start
    # Exact lookups already ran over the full document. A top-k subset can hide
    # conflicting values, so never infer uniqueness from the shortlist.
    refs=index.parts[:3] if getattr(index,'semantic',None) else (index.parts if active and len(index.parts)<=6 else index.search(question))
    return 'No unique labelled value.',refs,time.perf_counter()-start


def cached_answer(cache,index,question,active,baseline=False,raw=None,disk=None,captions=False,trace=None):
    start=time.perf_counter()
    route=trace if trace is not None else {}
    from voter_form import voter_request,voter_answer
    if raw and not baseline and voter_request(question):
        route['method']='Voter form OCR'
        value,refs=voter_answer(raw,question)
        return value,refs,time.perf_counter()-start
    from identity_field import uid_question,uid_field
    if uid_question(question):
        route['method']='Local ID checksum'
        if not raw or baseline:
            return 'I could not verify this field in baseline mode.',[],time.perf_counter()-start
        value,refs=uid_field(raw)
        return (refs[0].body if refs else value),refs,time.perf_counter()-start
    semantic=getattr(index,'semantic',None)
    cache_id=key('answers-v3.7',bool(semantic),doc_key(raw or b'',captions),baseline,question.strip(),active)
    if cache_id in cache:
        route['method']='Session cache'
        answer,refs,_=cache[cache_id]
        return answer,refs,None
    saved=disk.get(cache_id) if disk else None
    if saved:
        route['method']='Disk cache'
        return saved[0],unpack(saved[1]),None
    from section_lookup import numbered_topics, document_field, named_section, outline_answer, education_source
    if baseline:
        answer,refs,_=ask(index,question,False)
        route['method']='Baseline'
    else:
        source=None
        topics=None
        if raw and any(p.kind=='Text' for p in index.parts):
            source=index.document(raw) if isinstance(index,DeferredIndex) else raw
            from semantic_v3 import explicit_count
            topics=((explicit_count(index.records,question) if semantic else None) or numbered_topics(source,question) or document_field(source,question)
                    or education_source(source,question) or named_section(source,question) or outline_answer(source,question))
        if topics:
            answer,refs=topics
            route['method']=refs[0].kind
        else:
            answer,refs,_=quick_answer(index,question,active,route)
            route['method']=('Passage' if refs and refs[0].kind=='Excerpt' else 'Table math' if answer.startswith(('Computed | ','Answer:')) else
                             'Review evidence' if answer.startswith('No unique') else 'Source lookup')
    if (active or semantic) and not baseline and answer=='No unique labelled value.' and refs:
        from grounding import grounded
        from evidence import row_match
        ambiguous=row_match(index.parts,question)
        if ambiguous and ambiguous[0].startswith('No unique'):
            route['method']='Conflicting cells'
            answer='Conflicting sources. Specify a page or table.'
        else:
            try:
                result,candidates=None,[]
                if semantic:
                    try:
                        result,candidates=semantic.search(question,route,source)
                    except Exception as error:
                        route['fallback']=type(error).__name__
                if result:
                    answer,refs=result
                elif candidates:
                    from grounding import select_evidence,NO_EVIDENCE
                    from dataclasses import replace
                    before=time.perf_counter()
                    selected=select_evidence(question,candidates) if active else []
                    route['reader_seconds']=time.perf_counter()-before
                    if selected:
                        p=selected[0]
                        answer,refs=p.body,[replace(p,kind='Supported passage',image=b'',caption=p.kind)]
                        route['method']='Local evidence selection'
                    else:
                        answer,refs=NO_EVIDENCE,candidates[:3]
                        route['method']='Insufficient evidence'
                elif active:
                    answer,refs=grounded(index,question,refs,route)
                elif semantic:
                    refs=index.search(question)
            except (OSError,RuntimeError,ValueError,httpx.HTTPError):
                route['method']='Reader unavailable'
                answer='Local reader unavailable. Check Ollama and retry.'
    value=answer,refs,time.perf_counter()-start
    if route['method']=='Reader unavailable': return value
    if len(cache)>=24: cache.pop(next(iter(cache)))
    cache[cache_id]=value
    if disk and not answer.startswith(('No unique','I could not verify','Conflicting sources')):
        disk.put(cache_id,[answer,pack(refs)])
    return value


