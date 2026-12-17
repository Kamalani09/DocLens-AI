"""Desktop smoke test with synthetic data. No user documents."""
from app import build
from engine import cached_answer,DeferredIndex
from core import Part,parse
from semantic_v3 import explicit_count
from evidence import passages
from runtime_v2 import Disk
from tempfile import TemporaryDirectory
from streamlit.testing.v1 import AppTest
from evaluate_v3 import fixtures
from unittest.mock import patch
import pymupdf as pdf

def counts(s):
    return explicit_count(list(passages([Part(1,'Text',s)])),'How many products are shown initially?')
assert counts('The catalog displays the first 31 matching products.')[0]=='31 products'
assert not counts('The catalog displays up to 30 products.')
assert not counts('The app shows the first 31 products.\nThe store displays the first 50 products.')
assert not counts('The app displays the first 31 reviews.')
raw=next(fixtures(False))[1]
doc=build(raw,True,'candidate.pdf')
with TemporaryDirectory() as folder:
    disk=Disk(folder)
    doc[0].prepare_v3(disk)
    doc[0].semantic.future.result()
    other=DeferredIndex(doc[0].parts)
    other.prepare_v3(disk)
    other.semantic.future.result()
    assert other.semantic.source=='disk'
    other.close()
ui=AppTest.from_string('from app import main;main()',default_timeout=180)
for k,v in dict(doc=doc,sample=False,captions=False,file_id=None).items(): ui.session_state[k]=v
ui.run()
ui.toggle[0].set_value(True).run()
ui.text_input[0].set_value('Whose resume is this?')
with patch('grounding.stream',side_effect=AssertionError):
    next(b for b in ui.button if b.label=='Get answer').click().run()
assert not ui.error and not ui.exception,(ui.error,ui.exception)
assert any(s.value=='Avery Chen' for s in ui.subheader)
print('UI, count scope, ambiguity and opt-in disk reuse passed')

