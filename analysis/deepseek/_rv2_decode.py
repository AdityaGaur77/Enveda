"""Re-review: decode the NEW payload in kaggle/p514-vt2 cell 27, compare, compile, inspect nfp block."""
import ast, base64, json, os, re, sys, zlib

ROOT = r'C:\Users\adity\Downloads\Enveda'
NB = os.path.join(ROOT, 'kaggle', 'p514-vt2', 'casmi26-p514-vt2.ipynb')
NB_CPU = os.path.join(ROOT, 'kaggle', 'p514-vt2-cpu', 'casmi26-p514-vt2.ipynb')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work', 'vt2_review')
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(ROOT, 'analysis', 'deepseek'))
from patch_vt2 import VT2_SRC

nb = json.load(open(NB, encoding='utf-8'))
cells = nb['cells']
print('GPU notebook: cells', len(cells), 'code', sum(1 for c in cells if c['cell_type'] == 'code'))

# 1. locate + decode the vt2 payload
found = []
for i, c in enumerate(cells):
    if c['cell_type'] != 'code':
        continue
    s = c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
    j = s.find('_vt2_src = _vt2z.decompress(base64.b64decode(')
    if j >= 0:
        m = re.search(r"\(\s*'([A-Za-z0-9+/=\s]+)'\s*\)", s[j:])
        lit = re.sub(r'\s+', '', m.group(1))
        raw = zlib.decompress(base64.b64decode(lit)).decode('utf-8')
        found.append((i, lit, raw))
print('vt2 payload cells:', [f[0] for f in found])
for i, lit, raw in found:
    print(' cell', i, 'b64 chars', len(lit), 'decoded', len(raw), 'lines', raw.count('\n'),
          '== VT2_SRC:', raw == VT2_SRC)
    open(os.path.join(OUT, 'p514_gpu_vt2_decoded.py'), 'w', encoding='utf-8', newline='').write(raw)

# 2. compile every code cell; compile vt_core + payload
bad = []
for i, c in enumerate(cells):
    if c['cell_type'] != 'code':
        continue
    s = c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
    try:
        ast.parse(s)
    except SyntaxError as e:
        bad.append((i, e.lineno, e.msg, s))
print('code cells failing ast.parse:', [(b[0], b[1], b[2]) for b in bad])

# embedded VT files (plain text in this notebook?)
s27 = cells[27]['source'] if isinstance(cells[27]['source'], str) else ''.join(cells[27]['source'])
print('cell 27 chars', len(s27), '| has VT_CFG', 'VT_CFG =' in s27, '| has [vt2] log', '[vt2] molecules=' in s27)
m = re.search(r'_VT_FILES = (\{.*?\})\n\ndef _vt_find', s27, re.S)
if not m:
    m = re.search(r'_VT_FILES = (\{.*?\})\n\n', s27, re.S)
try:
    d = ast.literal_eval(m.group(1))
    print('_VT_FILES keys', list(d), {k: len(v) for k, v in d.items()})
    for name, text in d.items():
        open(os.path.join(OUT, 'p514_gpu_' + name), 'w', encoding='utf-8', newline='').write(text)
    try:
        compile(d['vt_core.py'] + VT2_SRC, 'vt_core_plus_vt2', 'exec')
        print('[OK] cell-27 vt_core.py + new VT2_SRC compiles', len(d['vt_core.py']) + len(VT2_SRC))
    except SyntaxError as e:
        print('[FAIL] combined compile', e)
    # compare to a511 base
    a511 = json.load(open(os.path.join(ROOT, 'kaggle', 'a511-nist', 'casmi26-a511-nist.ipynb'), encoding='utf-8'))
    s53 = a511['cells'][53]['source'] if isinstance(a511['cells'][53]['source'], str) else ''.join(a511['cells'][53]['source'])
    m2 = re.search(r'_VT_FILES = (\{.*?\})\n', s53, re.S)
    d2 = ast.literal_eval(m2.group(1))
    for name, b64 in d2.items():
        ref = base64.b64decode(b64).decode('utf-8')
        print(' ', name, 'identical to a511:', ref == d.get(name))
except Exception as e:
    print('could not literal_eval _VT_FILES:', repr(e))

# 3. is the CPU notebook still the old payload?
nb2 = json.load(open(NB_CPU, encoding='utf-8'))
for i, c in enumerate(nb2['cells']):
    if c['cell_type'] != 'code':
        continue
    s = c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
    j = s.find('_vt2_src = _vt2z.decompress(base64.b64decode(')
    if j >= 0:
        m = re.search(r"\(\s*'([A-Za-z0-9+/=\s]+)'\s*\)", s[j:])
        raw = zlib.decompress(base64.b64decode(re.sub(r'\s+', '', m.group(1)))).decode('utf-8')
        print('CPU notebook cell', i, 'payload == NEW VT2_SRC:', raw == VT2_SRC,
              '| has nfp fix:', "rerank fingerprints must match the NEW list" in raw)
