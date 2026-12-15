"""Check the sibling GPU notebook p514-vt2 for the same payload / VT_CFG."""
import base64, json, os, re, zlib, sys
ROOT = r'C:\Users\adity\Downloads\Enveda'
sys.path.insert(0, os.path.join(ROOT, 'analysis', 'deepseek'))
from patch_vt2 import VT2_SRC

for rel in ('kaggle/p514-vt2/casmi26-p514-vt2.ipynb', 'kaggle/p514-vt2-cpu/casmi26-p514-vt2.ipynb'):
    nb = json.load(open(os.path.join(ROOT, rel), encoding='utf-8'))
    hit = None
    for i, c in enumerate(nb['cells']):
        if c.get('cell_type') != 'code':
            continue
        s = c['source'] if isinstance(c['source'], str) else ''.join(c['source'])
        j = s.find('_vt2_src = _vt2z.decompress(base64.b64decode(')
        if j >= 0:
            m = re.search(r"\(\s*'([A-Za-z0-9+/=\s]+)'\s*\)", s[j:])
            raw = zlib.decompress(base64.b64decode(re.sub(r'\s+', '', m.group(1)))).decode('utf-8')
            hit = (i, raw == VT2_SRC, len(raw))
        if 'VT_CFG =' in s:
            k = s.find('VT_CFG =')
            cfg = s[k:k + 400].splitlines()[0]
    print(rel, '| vt2 cell', hit, '| cfg:', cfg[:220])
