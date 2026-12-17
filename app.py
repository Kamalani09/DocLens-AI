from upload_reader import parse_upload
from pathlib import Path
import os
from runtime_v2 import Disk, doc_key, key, pack, unpack, generate
from engine import DeferredIndex, cached_answer, quick_answer
import time
import streamlit as st
import pandas as pd
import pymupdf as pdf
from core import lookup, parse, render


from html import escape
import re


def answer_sections(answer):
    """Separate explicit model headings and inline equations without calculating new values."""
    clean = answer.replace('**', '').replace('`', '').strip()
    clean = re.sub(r'(?i)^#{0,4}\s*(?:answer|result)\s*:\s*', '', clean)
    sections = re.split(r'(?i)\s*#{0,4}\s*(?:calculation|arithmetic|working)\s*:\s*', clean, maxsplit=1)
    if len(sections)==2 and 'insufficient evidence' in sections[1].lower():
        return sections[0], ''
    if len(sections) == 2 and all(sections):
        return sections
    number = r'[-+]?\d[\d,]*(?:\.\d+)?%?'
    match = re.search(rf'{number}(?:\s*[-+*/×÷−]\s*{number})+\s*=\s*({number})(?![\d.])', clean)
    if match:
        return clean[:match.start()] + match[1] + clean[match.end():], match[0]
    return clean, ''


def show_answer(query, answer, refs, sample):
    if answer.startswith(('I could not verify','Conflicting sources','Local reader unavailable')):
        st.warning(answer)
        st.caption('The retrieved passages below are candidates, not confirmed answers.')
        return
    if refs and refs[0].kind=='Supported passage':
        st.caption('SOURCE PASSAGE SELECTED BY GEMMA')
        st.text(answer)
        st.caption(f'Page {refs[0].page} / {refs[0].caption}')
        return
    if refs and refs[0].kind=='Education':
        if answer.startswith('Several institutions'):
            st.warning(answer)
        for ref in refs:
            st.caption(f'{ref.kind} / Page {ref.page}')
            st.text(ref.title)
        return
    if refs and refs[0].kind=='Excerpt':
        st.caption('FROM THE DOCUMENT')
        for part in refs:
            st.text(part.body)
            st.caption(f'Page {part.page} / {part.title}')
        return
    if refs and refs[0].kind=='Outline':
        st.subheader(refs[0].title)
        st.caption(f'Source: page {refs[0].page} / Section highlights')
        for line in answer.splitlines():
            if line.startswith('\u2022 '):
                st.text(line)
            else:
                st.html('<strong>'+escape(line)+'</strong>')
        return
    if refs and refs[0].kind=='Section':
        st.subheader(refs[0].title)
        for ref in refs:
            for line in ref.body.splitlines():
                item=line.lstrip('\u2022\u25aa- ')
                label,sep,detail=item.partition(': ')
                if sep and len(label)<100:
                    st.html('<strong>'+escape(label)+'</strong>')
                    st.text(detail)
                else:
                    st.text(item)
            st.caption(f'Source: page {ref.page} / {ref.title}')
        return
    if refs and refs[0].kind in ('Heading','Field'):
        st.subheader(answer)
        st.caption(f'Source: page {refs[0].page} / '+('resume heading (inferred)' if refs[0].kind=='Heading' else 'labelled field'))
        return
    if refs and refs[0].kind=='Checklist':
        st.caption(f'{len(answer.splitlines())} topics')
        for ref in refs:
            st.caption(f'Page {ref.page}')
            for item in ref.body.splitlines():
                heading, _, details = item.partition(':')
                st.html(f'<strong>{escape(heading)}</strong>')
                if details:
                    st.text(details.strip())
        st.caption('Source: '+', '.join(f'Page {r.page}' for r in refs))
        return
    if answer.startswith('Row | '):
        label,result,detail=answer[6:].split('\n',2)
        st.metric(label,result)
        if detail: st.text(detail)
        st.caption(f'Source: page {refs[0].page} / {refs[0].title or "Table"}')
        return
    if answer.startswith('Computed | '):
        label,result,formula=answer[11:].split('\n',2)
        st.metric(label,result)
        st.text(formula)
        st.caption(f'Calculated from page {refs[0].page} / {refs[0].title or "Table"}')
        return
    hit = lookup(query, refs)
    if hit and answer.startswith(f'{hit[0]} (page '):
        value, page, kind = hit
        st.metric('Answer', value + (' units' if sample and value.isdigit() else ''))
        st.caption(f'Source · Page {page} · {kind}')
        return
    if answer=='No unique verified summary.':
        st.warning('No single table total or average could be verified. Include the table name and column.')
        for ref in refs:
            st.text(f'Page {ref.page} / {ref.title or "Table"}')
        return
    if answer.startswith('No unique labelled value.') and refs:
        st.markdown('**Closest sources**')
        st.caption('No unique answer was verified. Expand the sources to inspect them.')
        return
    if answer.startswith('No unique labelled value.') or not refs:
        st.markdown('**No clear match**')
        st.caption('Try a row name and column heading, or check the retrieved pages.')
        return
    summary, calculation = answer_sections(answer)
    if calculation and len(refs)==1 and refs[0].kind=='Table':
        from grid import summary_cell
        checked=summary_cell(refs,query)
        if checked and checked[0]==answer:
            st.metric('Verified against table rows',summary.removesuffix(' [1]'))
            st.caption(f'Page {refs[0].page} / {refs[0].title}')
            st.text(calculation)
            if re.search(r'(?im)^"?savings?"?,',refs[0].body):
                st.caption('The report includes savings in this total.')
            return
    computed = bool(calculation and answer.startswith('Answer: ') and len(refs)==1 and refs[0].kind=='Table' and re.fullmatch(r'[0-9]+ - [0-9]+ = -?[0-9]+',calculation))
    for label, body in [('Answer' if computed else 'Model answer', summary), ('Calculation', calculation)]:
        if body:
            st.caption(label)
            st.html(f'<div style="white-space:pre-wrap;overflow-wrap:anywhere;font-size:1.1rem;font-weight:600">{escape(body)}</div>')
    st.caption('Retrieved pages · ' + ', '.join(str(page) for page in dict.fromkeys(p.page for p in refs)))


def show_evidence(query, refs):
    hit = lookup(query, refs)
    for i, part in enumerate(refs, 1):
        matched = bool(hit and lookup(query, [part]) == hit)
        label = f'[{i}] {part.kind} · Page {part.page}' + (' · Match' if matched else '')
        with st.expander(label, expanded=matched):
            if part.image:
                st.image(part.image, width='stretch')
                if part.kind != 'Table' and part.caption:
                    st.text(part.caption)
                if part.kind == 'Table':
                    st.download_button('Download table CSV', part.body, f'table-page-{part.page}-{i}.csv',
                                       mime='text/csv', key=f'table-{i}')
                elif part.body and st.checkbox('Show OCR text', key=f'ocr-{i}'):
                    st.text(part.body)
            else:
                st.text(part.body)



@st.cache_resource(show_spinner=False, max_entries=1)
def sample_parts(raw):
    import base64, hashlib, json
    from core import Part
    artifact = Path("sample-parts.json")
    if artifact.exists():
        data = json.loads(artifact.read_text(encoding="utf8"))
        if data["sha256"] == hashlib.sha256(raw).hexdigest():
            def unpack(item):
                return Part(**dict(item, image=base64.b64decode(item["image"])))
            return tuple([unpack(item) for item in pool] for pool in data["pools"])
    return parse(raw, False)


def build(raw, model, name, sample=False, captions=False, disk=None):
    start = time.perf_counter()
    saved=disk.get(doc_key(raw,captions)) if disk else None
    if saved:
        parts,plain=map(unpack,saved)
    else:
        parts, plain = sample_parts(raw) if sample and not captions else parse_upload(raw, captions)
        if disk:
            disk.put(doc_key(raw,captions),[pack(parts),pack(plain)])
    return DeferredIndex(parts), DeferredIndex(plain), raw, model, time.perf_counter()-start, name


@st.cache_resource(show_spinner=False, max_entries=1)
def public_sample(raw):
    return build(raw, False, 'sample.pdf', sample=True)


def benchmark():
    annual = st.radio('Evaluation set', ['Shipment sample', 'Alphabet 2024'], horizontal=True) == 'Alphabet 2024'
    file = 'annual-results.csv' if annual else 'results.csv'
    frame = pd.read_csv(file)
    st.caption('20 exact-label questions on two financial pages. Values in USD millions. These examples informed parser changes.' if annual else
               '12 table cells and 8 printed chart labels. The separate scan check is excluded.')
    for col, mode, title in zip(st.columns(2), ['Structured','Plain'], ['Structured + OCR','Text only']):
        rows = frame[frame['mode']==mode]
        with col.container(border=True):
            st.metric(title, f"{rows.exact.sum()} / {len(rows)}")
            st.progress(float(rows.exact.mean()))
            page = 'correct_page' if annual else 'source'
            st.caption(f"Correct source {rows[page].mean():.0%}  ·  Page recall @ 3  {rows.recall3.mean():.0%}")
    st.info('Saved local results. Both readers use deterministic lookup. Retrieving the right page does not guarantee the right cell.')
    st.dataframe(frame, hide_index=True)
    st.download_button('Download results', Path(file).read_bytes(), file)
    files=[Path('v3-development.csv'),Path('v3-holdout.csv')]
    if all(p.exists() and p.stat().st_size>100 for p in files):
        sets=[pd.read_csv(p) for p in files]
        if all(len(frame)==70 for frame in sets):
            st.subheader('V3 / 140 synthetic questions')
            st.caption('Saved runs on generated PDFs. Answer checks use expected phrases or numbers. The baseline uses plain text and labelled lookups. Times exclude parsing and background indexing.')
            for label,data in zip(('Development','Reserved set'),sets):
                known=data[data.expected.notna()]
                unknown=data[data.expected.isna()]
                num=known[known.numeric]
                st.write(f"**{label}** / {data.correct.sum()}/70 overall / {known.correct.sum()}/60 answerable / {unknown.correct.sum()}/10 correct refusals")
                st.caption(f"Numeric {num.correct.sum()}/{len(num)} / Source {known.source.sum()}/60 / Retrieval Recall@5 {known.recall5.sum()}/60 / Text baseline {data.baseline.sum()}/70 / Median {data.ms.median():.1f} ms / P95 {data.ms.quantile(.95):.0f} ms")
                with st.expander('Review '+label.lower()+' cases'):
                    st.dataframe(data,hide_index=True)
                    st.download_button('Download '+label.lower(),data.to_csv(index=False),label+'.csv')

    results = Path('accuracy-results.csv')
    if results.exists():
        import pandas as pandas_lib
        run = pandas_lib.read_csv(results)
        known = run[run.expected_page.notna()]
        missing = run[run.expected_page.isna()]
        st.subheader('Local reader / synthetic handbook')
        st.caption('Saved Gemma 3 4B run on a three-page text PDF. Checks expected phrases and pages. This does not measure accuracy on your upload, tables or images.')
        st.write(f"Answer and source {int((known.correct & known.correct_source.eq(True)).sum())}/{len(known)} / Correct refusals {missing.correct.sum()}/{len(missing)} / Median {run.seconds.median():.2f} s")
        with st.expander('Review handbook answers and expected evidence'):
            st.dataframe(run)
            st.download_button('Download handbook results', results.read_bytes(), results.name)



def choose(question):
    st.session_state.question = question
    st.session_state.pop('result', None)


def main(public=False):
    st.set_page_config(page_title='DocLens AI · Evidence explorer', page_icon=':material/document_search:', layout='wide')
    st.markdown("""<style>
    .block-container{max-width:1240px;padding-top:3.4rem}
    h1,h2,h3{letter-spacing:-.035em}
    [data-testid="stSidebar"] h2{letter-spacing:-.04em}
    .lens-banner{background:linear-gradient(110deg,#0c253b,#095957);border-radius:18px;padding:25px 30px;margin-bottom:14px}
    .lens-banner strong{display:block;color:#98f1d5;font:700 11px sans-serif;letter-spacing:2px}
    .lens-banner .lens-title{color:#fff;font:700 clamp(26px,3vw,38px)/1.2 system-ui,sans-serif;letter-spacing:-.025em;margin:12px 0 6px}
    .lens-banner span{color:#d1e6ea;font-size:15px}
    </style>""",unsafe_allow_html=True)
    state=st.session_state
    captions=False
    disk=None
    cloud=False
    auto_text=False
    with st.sidebar:
        st.header(':material/document_search: DocLens AI V3')
        st.caption('DOCUMENT WORKSPACE')
        if public:
            upload,model=None,False
            st.write('**Shipment report**')
            st.caption('Interactive sample · 3 pages · OCR and table lookup. Uploads and local vision are available in the desktop version.')
        else:
            upload=st.file_uploader('Upload a PDF · up to 30 pages',type='pdf',max_upload_size=15)
            model=st.toggle('Local vision · Gemma 3 4B')
            if model:
                auto_text=st.checkbox('Answer unresolved questions from source passages with Gemma',value=True,
                                      help='Selects a source passage locally using text, table rows or OCR. Image generation and interpretation are not automatic.')
                captions=st.checkbox('Describe every image during upload', help='Slow on CPU. Use for figures without readable labels.')
                st.caption('Ollama processes every image during upload.' if captions else 'OCR first. Image analysis runs on request.')
            else:
                st.caption('Use local field lookups and ranked excerpts. Enable Gemma to review uncertain passages.')
        load=st.button('Index upload' if upload else 'Load sample',type='primary',width='stretch')
        if not public:
            with st.expander('Privacy and acceleration'):
                st.caption('Vulkan launcher' if os.getenv('DOCLENS_GPU')=='1' else 'Standard launcher / CPU')
                if st.checkbox('Save parsed content and answers locally',help='Unencrypted on this computer. Entries older than 7 days expire on next access.'):
                    disk=Disk()
                    if st.button('Clear saved cache'):
                        disk.clear()
                        state.answer_cache={}
                        st.success('Local disk cache cleared.')
                if os.getenv('GEMINI_API_KEY') and os.getenv('GEMINI_MODEL'):
                    cloud=st.checkbox('Allow Gemini for this question',help='Clicking Send to Gemini sends the question and retrieved text and images to Google. Provider fees and data policies may apply.')
        st.download_button('Download sample PDF', Path('sample.pdf').read_bytes(),'sample.pdf',width='stretch')
        st.divider()
        if upload is None:
            st.caption('READING THE REPORT')
            st.write('**01**  ·  Shipment table')
            st.write('**02**  ·  Dispatch chart')
            st.write('**03**  ·  Inventory scan')
        else:
            st.caption('SELECTED DOCUMENT')
            st.text(upload.name)
    st.markdown("""<div class="lens-banner"><strong>DOCLENS &nbsp; / &nbsp; DOCUMENT INTELLIGENCE</strong>
    <div class="lens-title" role="heading" aria-level="1">Explore the evidence</div><span>Compare answers and trace each value back to its page.</span></div>""",unsafe_allow_html=True)
    if load or ('doc' not in state and public):
        try:
            with st.spinner('Reading tables and images…'):
                if public:
                    current=public_sample(Path('sample.pdf').read_bytes())
                else:
                    raw=upload.getvalue() if upload else Path('sample.pdf').read_bytes()
                    name=upload.name if upload else 'sample.pdf'
                    if ('doc' in state and state.doc[2]==raw and state.get('captions')==captions
                            and state.sample==(upload is None)):
                        # Keep the current session's parsed document and any built indexes.
                        current=(*state.doc[:3],model,0.0,name)
                    else:
                        current=build(raw,model,name,sample=upload is None,captions=captions,disk=disk)
                        if 'doc' in state:
                            for old in state.doc[:2]: old.close()
                if not public and not (upload is None):
                    current[0].prepare_v3(disk)
                state.doc=current
                state.captions=captions
                state.answer_cache={}
                state.pop('explanation',None)
                state.sample=upload is None
                state.file_id=getattr(upload,'file_id',None)
                choose('What was West in June?' if state.sample else '')
                state.pop('page',None)
        except Exception as e:
            st.error('Could not prepare the sample.' if public else str(e))
            st.stop()
    tab, bench, perf=st.tabs(['Ask & compare','Benchmark','Performance'])
    with perf:
        dashboard=st.container()
    with bench: benchmark()
    with tab:
        if 'doc' not in state:
            dashboard.info('Load a document and ask a question to measure response times.')
            st.subheader('Start with the shipment report')
            st.caption('Choose Load sample in the sidebar, or upload your own PDF.')
            with pdf.open('sample.pdf') as doc:
                for i,(col,title) in enumerate(zip(st.columns(3),['Table','Chart','Scanned page'])):
                    with col.container(border=True):
                        st.markdown(f'**0{i+1}  /  {title}**')
                        st.image(render(doc[i]),width='stretch')
            return
        idx,base,raw,active,elapsed,name=state.doc
        if active!=model or captions!=state.get('captions',False) or state.file_id!=getattr(upload,'file_id',None):
            st.warning('Load the sample or index the upload to apply your changes.')
            return
        st.text(name+'   ·   '+('Local vision' if active else 'Table + OCR lookup'))
        for col,k in zip(st.columns(4),['Table','Figure','Scan','Prep time']):
            col.metric(k+'s' if k!='Prep time' else k, sum(p.kind==k for p in idx.parts) if k!='Prep time' else ('Reused' if elapsed==0 else '< 0.1 s' if elapsed<.1 else f'{elapsed:.1f} s'),border=True)
        if state.sample:
            for col,label,q in zip(st.columns(3),['West in June','Harbor dispatches','Inventory count'],
                    ['What was West in June?','How many units for Harbor?','How many units for Inventory?']):
                col.button(label,on_click=choose,args=(q,),width='stretch')
        semantic=getattr(idx,'semantic',None)
        if semantic and semantic.future:
            task=semantic.future
            status='Indexing passages in background' if not task.done() else (
                'Fallback search / indexing unavailable' if task.exception() else
                f'{len(semantic.rank.items)} passages / {semantic.elapsed or 0:.2f} s indexing / {semantic.source}')
            st.caption('BGE + BM25 / MiniLM reranker / '+status)
        elif not public and not state.sample:
            st.caption('Standard search / run fetch_models.py for V3 models')
        with st.form('search'):
            q=st.text_input('Question',key='question',max_chars=600,placeholder='Ask a question about this document')
            submit=st.form_submit_button('Get answer',type='primary')
        if submit:
            state.pop('result',None)
            if not q.strip():
                st.warning('Enter a question first.')
            else:
                try:
                    trace={}
                    began=time.perf_counter()
                    with st.spinner('Checking the document…'):
                        answers=[cached_answer(state.setdefault("answer_cache",{}),idx,q.strip(),active and auto_text,raw=raw,disk=disk,captions=captions,trace=trace)]
                    state.setdefault('timings',[]).append(dict(method=trace['method'],router=trace.get('router','Rules'),
                        ranking_ms=round(trace['rank_seconds']*1000) if 'rank_seconds' in trace else None,
                        reader_ms=round(trace['reader_seconds']*1000) if 'reader_seconds' in trace else None,
                        intent=trace.get('intent'),index_ms=trace.get('index_ms'),fallback=trace.get('fallback'),ms=round((time.perf_counter()-began)*1000,1)))
                    state.result=(q,answers)
                    refs=answers[0][1]
                    hit=lookup(q,refs)
                    state.page=hit[1] if hit else (refs[0].page if refs else 1)
                except Exception as e:
                    st.error('Search failed. Please retry.' if public else str(e))
        state.timings=state.get('timings',[])[-50:]
        with dashboard:
            st.subheader('Session performance')
            st.caption('Backend elapsed time including routing and cache reads. Browser rendering is excluded. Last 50 requests.')
            recent=state.get('timings',[])[-50:]
            if recent:
                df=pd.DataFrame(recent)
                for col,label,val in zip(st.columns(3),['Requests','Median','P95'],[len(df),f'{df.ms.median():,.1f} ms',f'{df.ms.quantile(.95):,.1f} ms']):
                    col.metric(label,val,border=True)
                st.dataframe(df.iloc[::-1],hide_index=True)
            else: st.info('Ask a question to see timings.')
        if 'result' not in state: return
        query,answers=state.result
        from identity_field import uid_question,uid_field
        from voter_form import voter_request
        private_lookup=uid_question(query) or voter_request(query)
        if not private_lookup and len(answers)==1 and st.button('Compare with text only'):
            try:
                with st.spinner('Checking the text-only baseline…'):
                    answers.append(cached_answer(state.answer_cache,base,query.strip(),active,True))
            except Exception as e:
                st.error('Comparison unavailable.' if public else str(e))
        st.divider()
        st.caption('RESULTS FOR')
        st.text(query)
        for col,title,(answer,refs,seconds) in zip(st.columns(len(answers)),['Structured + visual','Text only'],answers):
            with col:
                with st.container(border=True):
                    st.caption(title.upper()+'   /   '+('Cached' if seconds is None else '< 0.01 s' if seconds < .01 else f'{seconds:.2f} s'))
                    if refs and refs[0].kind=='Aadhaar':
                        st.caption(f'Aadhaar / Page {refs[0].page} / Checksum passed')
                        if st.button('Reveal number for this view'):
                            digits,verified=uid_field(raw)
                            if verified:
                                st.text(' '.join(digits[i:i+4] for i in range(0,12,4)))
                                st.button('Hide number')
                        else:
                            st.text(answer)
                    else:
                        show_answer(query,answer,refs,state.sample)
                st.caption('RETRIEVED EVIDENCE')
                show_evidence(query,refs)
        primary, sources, _ = answers[0]
        if not private_lookup and sources and (active or cloud):
            provider='Gemini' if cloud else 'Gemma'
            st.caption('Optional AI explanation. Check interpretations against the source.')
            label='Send to Gemini' if cloud else ('Explain each topic with Gemma' if sources[0].kind=='Checklist' else 'Ask Gemma for an explanation')
            identity=key('model-v3.0',primary,doc_key(raw,captions),query,provider,os.getenv('GEMINI_MODEL','') if cloud else 'gemma3:4b')
            previous=state.get('explanation')
            if previous and previous[0]==identity:
                st.caption(provider+' / '+previous[2])
                st.text(previous[1])
            elif st.button(label):
                output=st.empty()
                began=time.perf_counter()
                first=[]
                def progress(text):
                    if not first:
                        first.append(time.perf_counter()-began)
                        output.caption('Generating an optional explanation...')
                try:
                    saved=disk.get(identity) if disk else None
                    if saved:
                        output.text(saved)
                        answer=saved
                        timing='Disk cache'
                    else:
                        output.caption('Waiting for '+provider+'...')
                        prompt=query
                        if sources[0].kind=='Checklist':
                            prompt+=' Explain each numbered item briefly and keep the original numbering.'
                        answer=generate(prompt,sources,cloud,progress)
                        from grounding import review_explanation
                        answer=review_explanation(answer,sources)
                        output.text(answer)
                        timing=f'First text {first[0]:.2f} s / total {time.perf_counter()-began:.2f} s'
                        if disk: disk.put(identity,answer)
                    state.explanation=(identity,answer,timing)
                    state.setdefault('timings',[]).append(dict(method=provider,router='Explicit request',ms=round((time.perf_counter()-began)*1000,1)))
                    st.caption(timing)
                except Exception as err:
                    st.error(f'{provider} failed ({type(err).__name__}). Check the provider settings.')
        with st.expander('Inspect original PDF'):
            with pdf.open(stream=raw,filetype='pdf') as doc:
                n=st.number_input('Page',1,len(doc),key='page')
                if st.checkbox('Show original page'):
                    st.image(render(doc[n-1]),width=750)


if __name__=='__main__':
    main()




