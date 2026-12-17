"""Regression for short questions about a resume with a separate role line."""
import pymupdf as pdf
from layout import layout
from section_lookup import document_field
d=pdf.open()
page=d.new_page()
page.insert_text((40,50),'Avery Chen',fontsize=19)
page.insert_text((40,70),'Data Engineer')
page.insert_text((40,90),'avery@example.org')
page.insert_text((40,110),'Education')
source=layout(d.tobytes())
for q in ('Her name?', 'His full name?', 'Their name?', 'What is the candidate’s name?', 'Name?'):
    assert document_field(source,q)[0]=='Avery Chen',q
for q in ('Her university name?', 'Her company name?', 'Her manager name?'):
    assert document_field(source,q) is None,q
print('8 field checks passed')
