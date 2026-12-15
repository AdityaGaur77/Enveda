"""Build kaggle/vt509-nist-negmode = kaggle/vt509-nist + kaggle/p500/negmode_cell.py as the last cell.
Markdown cells are emptied (Kaggle rejects notebooks over ~1 MB with a bare 400).
py -3.11 -I -X utf8 analysis/negmode/build.py"""
import json, os

ROOT = 'C:/Users/adity/Downloads/Enveda'
SRC, DST, NAME = f'{ROOT}/kaggle/vt509-nist', f'{ROOT}/kaggle/vt509-nist-negmode', 'casmi26-vt509-nist-negmode'

nb = json.load(open(f'{SRC}/casmi26-vt509-nist.ipynb', encoding='utf-8'))
for c in nb['cells']:
    if c['cell_type'] == 'markdown':
        c['source'] = []
cell = open(f'{ROOT}/kaggle/p500/negmode_cell.py', encoding='utf-8').read()
nb['cells'].append(dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                        source=cell.splitlines(keepends=True)))
meta = json.load(open(f'{SRC}/kernel-metadata.json', encoding='utf-8'))
meta.pop('id_no', None)
meta.update(id=f'ditygr/{NAME}', title='casmi26 vt509-nist negmode', code_file=f'{NAME}.ipynb')
os.makedirs(DST, exist_ok=True)
out = f'{DST}/{NAME}.ipynb'
with open(out, 'w', encoding='utf-8', newline='\n') as h:
    json.dump(nb, h, ensure_ascii=False, indent=1)
json.dump(meta, open(f'{DST}/kernel-metadata.json', 'w', encoding='utf-8'), indent=2)
size = os.path.getsize(out)
print(out, size, 'bytes', len(nb['cells']), 'cells')
assert size < 1_000_000, 'notebook over 1 MB: Kaggle push fails with 400'
