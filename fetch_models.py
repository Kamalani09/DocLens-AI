"""Download public ONNX assets only. Never sends user data."""
import httpx,hashlib,json
from pathlib import Path
for name,repo,file in [('cross','cross-encoder/ms-marco-MiniLM-L6-v2','onnx/model_quint8_avx2.onnx'),('bge','BAAI/bge-small-en-v1.5','onnx/model.onnx')]:
    folder=Path('models')/name
    folder.mkdir(parents=True,exist_ok=True)
    info=httpx.get('https://huggingface.co/api/models/'+repo+'?blobs=true',follow_redirects=True,timeout=60).raise_for_status().json()
    for asset,out in [(file,'model.onnx'),('tokenizer.json','tokenizer.json')]:
        entry=next(x for x in info['siblings'] if x['rfilename']==asset)
        target=folder/out
        if target.exists() and target.stat().st_size==entry['size']: continue
        url=f"https://huggingface.co/{repo}/resolve/{info['sha']}/{asset}"
        with httpx.stream('GET',url,follow_redirects=True,timeout=120) as resp:
            if resp.status_code!=200: raise RuntimeError(resp.status_code)
            tmp=target.with_suffix('.part')
            with tmp.open('wb') as f:
                for chunk in resp.iter_bytes(): f.write(chunk)
        assert tmp.stat().st_size==entry['size']
        if 'lfs' in entry: assert hashlib.sha256(tmp.read_bytes()).hexdigest()==entry['lfs']['sha256']
        tmp.replace(target)
        print(name,out,target.stat().st_size,flush=True)
    (folder/'revision.txt').write_text(repo+' '+info['sha'])

