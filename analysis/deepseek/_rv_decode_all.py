"""Decode all _VT_FILES payloads and print the runner."""
import base64, json, os, re

ROOT = r'C:\Users\adity\Downloads\Enveda'
NB = os.path.join(ROOT, 'kaggle', 'a511-nist', 'casmi26-a511-nist.ipynb')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work', 'vt2_review')

nb = json.load(open(NB, encoding='utf-8'))
cell = nb['cells'][53]
src = cell['source'] if isinstance(cell['source'], str) else ''.join(cell['source'])
m = re.search(r'_VT_FILES = (\{.*?\})\n', src, re.S)
d = eval(m.group(1))
for name, b64 in d.items():
    raw = base64.b64decode(b64)
    open(os.path.join(OUT, name), 'wb').write(raw)
    print(name, len(raw))
print('done')
