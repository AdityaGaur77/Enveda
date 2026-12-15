"""Show context around the vt2 blob in cell 28 and decode it."""
import base64, json, os, re, zlib

ROOT = r'C:\Users\adity\Downloads\Enveda'
NB = os.path.join(ROOT, 'kaggle', 'p514-vt2-cpu', 'casmi26-p514-vt2.ipynb')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work', 'vt2_review')
os.makedirs(OUT, exist_ok=True)

nb = json.load(open(NB, encoding='utf-8'))
src = nb['cells'][28]['source']
if isinstance(src, list):
    src = ''.join(src)

pos = 39822
print('=== context before ===')
print(src[max(0, pos - 2500):pos])
print('\n=== blob head ===')
print(src[pos:pos + 200])
print('\n=== context after ===')
print(src[pos + 3860:pos + 3860 + 3000])

lit = src[pos:pos + 3860]
raw = zlib.decompress(base64.b64decode(lit))
open(os.path.join(OUT, 'p514_vt2_decoded.py'), 'wb').write(raw)
print('\nDECODED', len(raw), 'bytes')
print(raw[:500].decode('utf-8', 'replace'))
