from streamlit.testing.v1 import AppTest
ui=AppTest.from_file('demo.py',default_timeout=180).run()
def clean():
    assert not ui.exception and not ui.error,(ui.exception,ui.error)
clean()
assert not ui.toggle and not ui.get('file_uploader')
for label,value,page in [('Harbor dispatches',416,2),('Inventory count',519,3),('West in June',250,1)]:
    for target in [label,'Get answer']:
        next(b for b in ui.button if b.label==target).click().run()
        clean()
    assert any(t.value==f'{value} units' for t in ui.metric)
    assert any(f'Source · Page {page} ·' in t.value for t in ui.caption)
    assert ui.number_input[0].value==page
next(b for b in ui.button if b.label=='Get answer').click().run()
clean()
assert any('Cached' in t.value for t in ui.caption)
next(b for b in ui.button if b.label=='Compare with text only').click().run()
clean()
assert any('TEXT ONLY' in t.value for t in ui.caption)
ui.radio[0].set_value('Alphabet 2024').run()
clean()
assert 'original_page' in ui.dataframe[0].value.columns
print('Demo OK')

