"""Dump frozen cells 30 and 41 (ICE budget gate + the pipeline's own ICE/GL pass)."""
import base64
import json
import re
from pathlib import Path

nb = json.loads(Path('kaggle/p514-vt2-cpu/casmi26-p514-vt2.ipynb').read_text(encoding='utf-8'))
cells = [''.join(c.get('source', [])) for c in nb['cells']]
m = None
for src in cells:
    m = re.search(r'FROZEN_B64\s*=\s*[\'"]([A-Za-z0-9+/=]{1000,})[\'"]', src)
    if m:
        break
j = json.loads(base64.b64decode(m.group(1)))
srcs = [''.join(c.get('source', [])) for c in j['cells']]

for k in (26, 30, 41):
    s = srcs[k]
    Path(f'analysis/deepseek/work/frozen_c{k:02d}.py').write_text(s, encoding='utf-8')
    print(f'\n########## frozen cell {k} ({len(s)} chars) ##########')
    lines = s.splitlines()
    for ln in lines[:45]:
        print('   ', ln[:200])
