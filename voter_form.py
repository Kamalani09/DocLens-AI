"""Conservative two-column field reading for bilingual voter forms."""
import csv,io,re,subprocess,time
import pymupdf as pdf
from core import Part

def voter_request(q):
    q=re.sub(r"[^\w]+"," ",q.lower()).strip()
    words=set(q.split())
    return bool(words & {'voter','elector','voters','electors'} and
                words & {'name','who'} and
                words <= set('a an who what whats s is of the voter electors voters elector name full please tell give show me this registered in document card id on first last surname'.split()))

def read_lines(pix):
    data=subprocess.run(['tesseract','stdin','stdout','--psm','11','tsv'],
        input=pix.tobytes('png'),capture_output=True,timeout=25,check=True).stdout.decode()
    lines={}
    for r in csv.DictReader(io.StringIO(data),delimiter='\t',quoting=csv.QUOTE_NONE):
        if not r['text']: continue
        k=tuple(r[key] for key in ('block_num','par_num','line_num'))
        lines.setdefault(k,[]).append(r)
    for group in lines.values():
        x=min(int(r['left']) for r in group)/pix.width
        y=sum(int(r['top'])+int(r['height'])/2 for r in group)/len(group)/pix.height
        yield x,y,' '.join(r['text'] for r in group),min(float(r['conf']) for r in group)

def pair(lines):
    labels={}
    for x,y,t,c in lines:
        if x>.43 or re.search('relative|father|mother|husband|spouse|guardian',t,re.I): continue
        hit=re.search(r'\b(first|last)\s+name\b',t,re.I)
        if hit:
            k=hit[1].lower()
            if k in labels: return
            labels[k]=y
    if set(labels)!={'first','last'}: return
    gap=labels['last']-labels['first']
    if gap<=0: return
    values=[]
    for k in ('first','last'):
        options=[(x,t) for x,y,t,c in lines if x>.48 and
                 -.46*gap < y-labels[k] < .46*gap and c>=80
                 and re.fullmatch(r"[a-zA-Z][a-zA-Z .'-]{1,60}",t)
                 and not re.search(r'\b(name|first|last|relative|gender|voter|age)\b',t,re.I)]
        if len(options)!=1: return
        values.append(options[0])
    if abs(values[0][0]-values[1][0])>.06: return
    return tuple(t for x,t in values)

def voter_answer(raw,q):
    refused=('I could not verify a unique voter name. Check the original page.',[])
    found={}
    try:
        with pdf.open(stream=raw,filetype='pdf') as doc:
            for p in doc:
                if not re.search(r'\b(voter|elector|epic)\b',p.get_text(),re.I): continue
                for img in p.get_image_info():
                    box=pdf.Rect(img['bbox']) & p.rect
                    if box.get_area()<.4*p.rect.get_area(): continue
                    crop=pdf.Rect(box.x0,box.y0,box.x1,box.y0+.4*box.height)
                    readings=[]
                    for width in (1314,1752):
                        z=width/box.width
                        if crop.height*z>2400: return refused
                        result=pair(list(read_lines(p.get_pixmap(matrix=pdf.Matrix(z,z),clip=crop))))
                        if not result: return refused
                        readings.append(result)
                    if readings[0]!=readings[1]: return refused
                    found[readings[0]]=p.number+1
    except (OSError,subprocess.SubprocessError,ValueError,RuntimeError):
        return refused
    if len(found)!=1: return refused
    (first,last),page=next(iter(found.items()))
    value=first if re.search(r'\bfirst\b',q,re.I) else last if re.search(r'\b(last|surname)\b',q,re.I) else first+' '+last
    return value,[Part(page,'Field',f'First name: {first}\nLast name: {last}')]

