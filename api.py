from upload_reader import parse_upload
from fastapi import FastAPI, UploadFile, Form, HTTPException
from core import *

app=FastAPI(title='DocLens AI',version='3.0')

@app.get('/health')
def health():
    return {'status':'ok'}

@app.post('/ask')
def query(file:UploadFile,question:str=Form(min_length=1,max_length=600),
          baseline:bool=Form(False),model:bool=Form(False)):
    try:
        from engine import DeferredIndex, cached_answer
        raw=file.file.read(15*1024*1024+1)
        start=time.perf_counter()
        parts,plain=parse_upload(raw,False)
        prepared=time.perf_counter()-start
        idx=DeferredIndex(plain if baseline else parts)
        try:
            if not baseline: idx.prepare_v3()
            trace={}
            a,refs,_=cached_answer({},idx,question,model,baseline,raw,trace=trace)
            if trace.get('method')=='Reader unavailable':
                raise HTTPException(503,'Local reader unavailable')
            supported=not a.startswith(('No unique','I could not verify','Conflicting sources','Several institutions'))
            return dict(supported=supported,source_pages=sorted({p.page for p in refs}) if supported else [],answer=a.removeprefix('Computed | ').removeprefix('Row | '),seconds=round(time.perf_counter()-start-prepared,4),
                        preparation_seconds=round(prepared,4),route=trace,
                        evidence=[dict(page=p.page,kind=p.kind,content=p.body,caption=p.caption) for p in refs])
        finally: idx.close()
    except httpx.HTTPError:
        raise HTTPException(503,'Local model unavailable')
    except (ValueError,RuntimeError,pdf.FileDataError) as exc:
        raise HTTPException(400,str(exc))

