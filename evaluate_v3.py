"""Reproducible local evaluation. Generated PDF inputs, never private uploads."""
import csv,re,time,sys,statistics
from pathlib import Path
import pymupdf as pdf
from engine import DeferredIndex,cached_answer
from core import parse,ask
from accuracy_cases import cases,handbook
from evidence import terms

def fixtures(alt):
    d=pdf.open()
    p=d.new_page()
    person='Rina Patel' if alt else 'Avery Chen'
    p.insert_text((40,60),person,fontsize=22)
    p.insert_text((40,85),'Data Engineer')
    p.insert_text((40,108),'demo@example.org')
    p.insert_text((40,150),'Education')
    rows=[('City','Melbourne'),('Degree','Applied Statistics'),('Language','Spanish'),('Employer','Blue River'),('Certification','Cloud Practitioner')]
    if alt: rows=[('City','Chennai'),('Degree','Computer Science'),('Language','Tamil'),('Employer','North Shore'),('Certification','Data Analytics')]
    for i,(k,v) in enumerate(rows): p.insert_text((40,200+i*40),k+': '+v)
    questions=['Who does this CV belong to?','Whose resume is this?','Who is this candidate?','Her full name?','Applicant name?'] if not alt else ['What is his name?','Who is the job applicant?','Name of the candidate?','Who owns this CV?','Their name?']
    yield 'resume',d.tobytes(),[(q,person,1) for q in questions]+[('What is the '+k+'?',v,1) for k,v in rows]
    if not alt:
        yield 'text',handbook(),cases[:9]+[('What is the minimum order?', '36 bottles',3)]
    else:
        d=pdf.open()
        lines=['The museum opens at noon.','The gallery closes on Tuesdays.','Children enter for free.','Tickets expire after ten days.','The curator is Dana West.',
               'Bicycles belong in the courtyard.','The tour begins in the lobby.','Flash photography is prohibited.','Audio guides are available in French.','The cafe serves vegetarian meals.']
        qs=['When can visitors first enter the museum?','Which day is the gallery shut?','Who pays nothing for entry?','How long are tickets valid?','Who is the curator?',
            'Where should I park a bike?','Where does the tour start?','What kind of photography is banned?','Which language is available for audio guides?','What kind of meals does the cafe serve?']
        for j in [0,5]:
            p=d.new_page()
            for i,t in enumerate(lines[j:j+5]): p.insert_text((44,80+60*i),t)
        museum=d.tobytes()
        yield 'text',museum,[(q,w,1+i//5) for i,(q,w) in enumerate(zip(qs,['noon','Tuesdays','Children','ten days','Dana West','courtyard','lobby','Flash','French','vegetarian']))]
    labels=('Lima Oslo Berlin Pune Paris Milan Tokyo Denver Sydney Rome' if not alt else 'Maple Oak Birch Pine Cedar Willow Cherry Palm Ash Elm').split()
    values=[143,281,395,472,521,645,712,813,926,188] if not alt else [354,182,226,498,392,615,732,859,951,165]
    for kind in ('finance','table','chart','scan'):
        d=pdf.open()
        questions=[]
        for j in [0,5]:
            p=d.new_page()
            if kind in ('table','finance'):
                header='Revenue' if kind=='finance' else 'July'
                p.insert_text((45,75),'Quarterly accounts in USD' if kind=='finance' else 'Outbound shipments')
                for x in (40,200,350,510): p.draw_line((x,110),(x,350))
                for y in range(110,351,40): p.draw_line((40,y),(510,y))
                data=[['Branch',header,'Costs' if kind=='finance' else 'August']]+[[labels[i],str(values[i]),str(values[i]-68)] for i in range(j,j+5)]
                for y,row in enumerate(data):
                    for x,item in zip((52,213,368),row): p.insert_text((x,135+y*40),item)
            else:
                if kind=='chart': p.insert_text((45,75),'Branch volumes')
                for i in range(j,j+5):
                    y=140+100*(i-j)
                    p.insert_text((64,y),labels[i]+'    '+str(values[i]),fontsize=19)
                    if kind=='chart': p.draw_rect((64,y+9,64+values[i]*.44,y+34),color=None,fill=(.1,.5,.65))
            for i in range(j,j+5):
                q=f'How many units for {labels[i]}?'
                if kind in ('table','finance'):
                    col=data[0][1+i%2]
                    q=f'What was {labels[i]} in {col}?' if kind=='table' else f'{labels[i]} {col}?'
                questions.append((q,str(values[i]-(68 if kind in ('table','finance') and i%2 else 0)),1+j//5))
        if kind=='scan':
            scan=pdf.open()
            for p in d:
                s=scan.new_page()
                s.insert_image(s.rect,stream=p.get_pixmap(matrix=pdf.Matrix(2,2)).tobytes())
            d=scan
        yield kind,d.tobytes(),questions
    neg=['How much does shipping cost?','What is the maximum hotel allowance?','Who manages the repair centre?','How many staff work at headquarters?','What is the policy on rental cars?','What year was the company founded?','Which airline is preferred?','When is payroll processed?','Which credit cards are accepted?','What is the holiday schedule?']
    if alt: neg=['What is the museum budget?','Which bank handles donations?','Is there a bus stop nearby?','How many guards work at night?','How much is a family membership?','What is the street address?','How many paintings are on display?','Which year was the gallery built?','What is the museum phone number?','Who designed the building?']
    yield 'unsupported',museum if alt else handbook(),[(q,None,None) for q in neg]

def matches(w,s):
    return bool(re.search(r'(?<!\w)'+re.escape(w.lower())+r'(?!\w)',s.lower()))

def run(alt):
    output=Path('v3-holdout.csv' if alt else 'v3-development.csv')
    tmp=output.with_suffix('.tmp')
    with tmp.open('w',newline='',encoding='utf8') as f:
        writer=None
        for kind,raw,tests in fixtures(alt):
            t=time.perf_counter()
            parts,plain=parse(raw)
            parse_ms=round(1000*(time.perf_counter()-t),1)
            idx,base=DeferredIndex(parts),DeferredIndex(plain)
            idx.prepare_v3()
            idx.semantic.future.result()
            print(kind,len(parts),flush=True)
            try:
                for q,w,page in tests:
                    tr={}
                    a,refs,dt=cached_answer({},idx,q,True,raw=raw,trace=tr)
                    refused=a.startswith(('I could not verify','No unique','Conflicting sources'))
                    correct=refused if w is None else matches(w,a) and not refused
                    if w and w.isdigit():
                        correct=bool(re.findall(r"\d+",a)==[w] or a.startswith(w+" (page "))
                    cited=bool(w and any(p.page==page and matches(w,p.body) for p in refs))
                    hits=idx.semantic.search(q,{},None)[1]
                    recall=bool(w and any(p.page==page and matches(w,p.body) for p in hits[:5]))
                    b,_,_=ask(base,q,False)
                    baseline=b.startswith('No unique') if w is None else matches(w,b)
                    row=dict(category=kind,question=q,expected=w,page=page,answer=a,correct=correct,source=cited if w else '',recall5=recall if w else '',
                             numeric=w.isdigit() if w else False,baseline=baseline,method=tr['method'],parse_ms=parse_ms,index_ms=round(idx.semantic.elapsed*1000),ms=round(dt*1000,1))
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    if not correct or (w and not cited): print('review',q,a[:90],flush=True)
            finally:
                idx.close()
                base.close()
    tmp.replace(output)
if __name__=='__main__': run('--holdout' in sys.argv)

