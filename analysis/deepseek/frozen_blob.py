"""Decode the p514 notebook's frozen blob and confirm the ICE/GL cells inside it."""
import base64
import hashlib
import json
import re
from pathlib import Path

for nb_path in ('kaggle/p514-vt2/casmi26-p514-vt2.ipynb',
                'kaggle/p514-vt2-cpu/casmi26-p514-vt2.ipynb'):
    nb = json.loads(Path(nb_path).read_text(encoding='utf-8'))
    cells = [''.join(c.get('source', [])) for c in nb['cells']]
    blob = None
    for i, src in enumerate(cells):
        m = re.search(r'FROZEN_B64\s*=\s*[\'"]([A-Za-z0-9+/=]{1000,})[\'"]', src)
        if m:
            blob = (i, m.group(1))
            break
    if not blob:
        print(nb_path, ': no FROZEN_B64 found')
        continue
    i, b64 = blob
    raw = base64.b64decode(b64)
    print(f'\n{nb_path}: FROZEN_B64 in cell {i}, {len(raw):,} bytes, sha256={hashlib.sha256(raw).hexdigest()[:16]}')
    j = json.loads(raw)
    srcs = [''.join(c.get('source', [])) for c in j['cells']]
    print(f'  frozen cells: {len(srcs)}')
    for pat in ("BASE_ICE", "ICE_BUDGET", "run_ice", "run_gl", "device='cuda'", "CELL19_ICE", "GPU required"):
        idx = [k for k, s in enumerate(srcs) if pat in s]
        print(f'  {pat!r:18} in cells {idx}')
    # the exact budget lines
    for k, s in enumerate(srcs):
        for ln in s.splitlines():
            if re.search(r'ICE_BUDGET|GL_BUDGET|BASE_ICE =|CELL19_ICE =|device=\'cuda\'', ln):
                print(f'    c{k:02d}: {ln.strip()[:150]}')
