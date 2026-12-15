"""Build kaggle/vt509-nist-selfcal: vt509-nist + kaggle/p500/selfcal_cell.py as the last cell, markdown emptied (<1 MB).
Run: py -3.11 -I -X utf8 analysis/selfcal/build.py"""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
src, out = root / 'kaggle/vt509-nist', root / 'kaggle/vt509-nist-selfcal'
nb = json.load(open(src / 'casmi26-vt509-nist.ipynb', encoding='utf8'))
assert "_VT_FILES = {'vt_core.py': '" in ''.join(nb['cells'][-1]['source']), 'last cell is not the VT cell'
for c in nb['cells']:
    if c['cell_type'] == 'markdown':
        c['source'] = ''
cell = (root / 'kaggle/p500/selfcal_cell.py').read_text(encoding='utf-8')
compile(cell, 'selfcal_cell.py', 'exec')
nb['cells'].append(dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=cell))
out.mkdir(exist_ok=True)
name = 'casmi26-vt509-nist-selfcal.ipynb'
json.dump(nb, open(out / name, 'w', encoding='utf8'), ensure_ascii=False)
m = json.load(open(src / 'kernel-metadata.json'))
m.pop('id_no', None)
m.update(id='ditygr/casmi26-vt509-nist-selfcal', title='casmi26 vt509-nist selfcal', code_file=name)
json.dump(m, open(out / 'kernel-metadata.json', 'w'), indent=2)
size = (out / name).stat().st_size
print('built', out, 'notebook bytes', size)
assert size < 1_000_000, size
