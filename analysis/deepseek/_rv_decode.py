"""Decode _VT_FILES['vt_core.py'] from cell 53 into work/vt2_review/vt_core_decoded.py."""
import base64, json, os, re

ROOT = r'C:\Users\adity\Downloads\Enveda'
NB = os.path.join(ROOT, 'kaggle', 'a511-nist', 'casmi26-a511-nist.ipynb')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work', 'vt2_review')
os.makedirs(OUT, exist_ok=True)

nb = json.load(open(NB, encoding='utf-8'))
cell = nb['cells'][53]
src = cell['source'] if isinstance(cell['source'], str) else ''.join(cell['source'])

# parse the _VT_FILES dict literal
m = re.search(r'_VT_FILES = (\{.*?\})\n', src, re.S)
d = eval(m.group(1))
print('files', list(d))
p = os.path.join(OUT, 'vt_core_decoded.py')
raw = base64.b64decode(d['vt_core.py'])
open(p, 'wb').write(raw)
print('wrote', p, len(raw), 'bytes')
# also save the rest of the cell for reference
open(os.path.join(OUT, 'cell53.py'), 'w', encoding='utf-8').write(src)
print('cell53 chars', len(src))
