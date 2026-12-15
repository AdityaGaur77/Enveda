"""Review helper: locate the patch targets in the notebook and decode the embedded vt_core.py."""
import base64, io, json, os, re, sys

ROOT = r'C:\Users\adity\Downloads\Enveda'
NB = os.path.join(ROOT, 'kaggle', 'a511-nist', 'casmi26-a511-nist.ipynb')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work', 'vt2_review')
os.makedirs(OUT, exist_ok=True)

_O1 = ("    for name, b64 in _VT_FILES.items():\n"
       "        open(os.path.join(vdir, name), 'wb').write(base64.b64decode(b64))\n")
_O2 = "    nw = np.array([d['n_window'] for d in R.values()]); f = np.array(firsts)\n"

nb = json.load(open(NB, encoding='utf-8'))
cells = nb['cells']
code = [(i, c) for i, c in enumerate(cells) if c.get('cell_type') == 'code']

def src(c):
    s = c.get('source', '')
    return s if isinstance(s, str) else ''.join(s)

print('cells', len(cells), 'code', len(code))
for name, old in (('O1', _O1), ('O2', _O2)):
    hits = [(i, src(c).count(old)) for i, c in code if old in src(c)]
    print(f'{name}: total={sum(n for _, n in hits)} hits={hits}')
    # also search the base64 payloads
    for i, c in code:
        t = src(c)
        for m in re.finditer(r"['\"]([A-Za-z0-9+/=\n]{200,})['\"]", t):
            if old in m.group(1):
                print('   found inside a long b64-ish literal in cell', i)

# find the VT cell
vtcell = [i for i, c in code if '# ===== VIRTUAL NATURAL-PRODUCT TIER' in src(c)]
print('vt cell ids', vtcell)
i = vtcell[0]
t = src(cells[i])
print('=== cell', i, 'len', len(t))
print(t[:3000])
