"""Extract the VT cell and any zlib+base64 vt2 payload from p514."""
import base64, json, os, re, zlib

ROOT = r'C:\Users\adity\Downloads\Enveda'
NB = os.path.join(ROOT, 'kaggle', 'p514-vt2-cpu', 'casmi26-p514-vt2.ipynb')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work', 'vt2_review')
os.makedirs(OUT, exist_ok=True)

nb = json.load(open(NB, encoding='utf-8'))
cells = nb['cells']
for i, c in enumerate(cells):
    src = c.get('source', '')
    if isinstance(src, list):
        src = ''.join(src)
    print(i, c.get('cell_type'), len(src))

i = 28
src = cells[i]['source']
if isinstance(src, list):
    src = ''.join(src)
open(os.path.join(OUT, 'p514_cell28.py'), 'w', encoding='utf-8').write(src)
print('\n=== cell 28 first 6000 ===')
print(src[:6000])
print('\n=== b64-ish literals ===')
for m in re.finditer(r"(['\"])([A-Za-z0-9+/=\s]{200,}?)\1", src):
    lit = m.group(2)
    print('literal at', m.start(), 'len', len(lit), 'head', lit[:40].replace('\n', ' '))
