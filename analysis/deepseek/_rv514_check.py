"""p514 review: compile every code cell, extract _VT_FILES, compare against a511, compile vt_core+VT2."""
import ast, base64, json, os, re, sys

ROOT = r'C:\Users\adity\Downloads\Enveda'
NB = os.path.join(ROOT, 'kaggle', 'p514-vt2-cpu', 'casmi26-p514-vt2.ipynb')
A511 = os.path.join(ROOT, 'kaggle', 'a511-nist', 'casmi26-a511-nist.ipynb')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work', 'vt2_review')
os.makedirs(OUT, exist_ok=True)

nb = json.load(open(NB, encoding='utf-8'))
cells = nb['cells']
print('notebook cells', len(cells), 'code', sum(1 for c in cells if c['cell_type'] == 'code'))

bad = []
for i, c in enumerate(cells):
    if c['cell_type'] != 'code':
        continue
    src = c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
    try:
        ast.parse(src)
    except SyntaxError as e:
        bad.append((i, e.lineno, e.msg, e.text))
print('code cells failing ast.parse:', len(bad))
for b in bad:
    print('  cell', b[0], 'line', b[1], b[2], repr(b[3])[:120])

# Extract _VT_FILES from cell 28
src28 = cells[28]['source'] if isinstance(cells[28]['source'], str) else ''.join(cells[28]['source'])
m = re.search(r'_VT_FILES = (\{.*?\})\n\ndef _vt_find', src28, re.S)
if not m:
    m = re.search(r'_VT_FILES = (\{.*?\})\n\n', src28, re.S)
d = ast.literal_eval(m.group(1))
print('\n_VT_FILES keys', list(d))
for name, text in d.items():
    p = os.path.join(OUT, 'p514_' + name)
    open(p, 'w', encoding='utf-8', newline='').write(text)
    print(name, len(text))

# a511 vt files from cell 53 base64
nb2 = json.load(open(A511, encoding='utf-8'))
s53 = nb2['cells'][53]['source'] if isinstance(nb2['cells'][53]['source'], str) else ''.join(nb2['cells'][53]['source'])
m2 = re.search(r'_VT_FILES = (\{.*?\})\n', s53, re.S)
d2 = ast.literal_eval(m2.group(1))
print('\na511 VT keys', list(d2))
for name, b64 in d2.items():
    raw = base64.b64decode(b64).decode('utf-8')
    p = os.path.join(OUT, 'a511_' + name)
    open(p, 'w', encoding='utf-8', newline='').write(raw)
    same = raw == d.get(name)
    print(name, len(raw), 'identical to p514:', same)

# compile vt_core + VT2_SRC as the cell will write it
sys.path.insert(0, os.path.join(ROOT, 'analysis', 'deepseek'))
from patch_vt2 import VT2_SRC
combined = d['vt_core.py'] + VT2_SRC
try:
    compile(combined, 'vt_core_plus_vt2', 'exec')
    print('\n[OK] p514 vt_core.py + VT2_SRC compiles', len(combined), 'chars')
except SyntaxError as e:
    print('\n[FAIL] combined does not compile:', e)

# the patched cell (cell 28) must compile after the two insertions
for old, new in [(None, None)]:
    pass
