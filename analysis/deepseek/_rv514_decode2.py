"""Decode the vt2 zlib+base64 payload in p514 cell 28, exactly as the cell does."""
import base64, json, os, re, zlib

ROOT = r'C:\Users\adity\Downloads\Enveda'
NB = os.path.join(ROOT, 'kaggle', 'p514-vt2-cpu', 'casmi26-p514-vt2.ipynb')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work', 'vt2_review')

nb = json.load(open(NB, encoding='utf-8'))
src = nb['cells'][28]['source']
if isinstance(src, list):
    src = ''.join(src)

i = src.index('_vt2_src = _vt2z.decompress(base64.b64decode(')
seg = src[i:]
m = re.search(r"\(\s*'([A-Za-z0-9+/=\s]+)'\s*\)", seg)
lit = re.sub(r'\s+', '', m.group(1))
print('literal len', len(lit), 'mod4', len(lit) % 4)
raw = zlib.decompress(base64.b64decode(lit))
open(os.path.join(OUT, 'p514_vt2_decoded.py'), 'wb').write(raw)
print('DECODED', len(raw), 'bytes', raw.count(b'\n'), 'lines')
