"""Read-only: map the p531s notebook's code cells to their decoded files and find
where the candidate list is first written and whether any cap > 25 exists.

We must know, for the 26-40 rescue idea:
  (a) the true execution order of the decoded cells,
  (b) the longest candidate row that can exist at the e160 fusion cell (cell_37).
"""
import json
import os
import re

NB = r'kaggle/p531s/casmi26-p531s.ipynb'
DEC = r'analysis/outside/p531s_decoded'

nb = json.load(open(NB, encoding='utf-8'))
cells = nb['cells']

# fingerprints of each decoded file: its first non-empty, non-comment line
def fp(text):
    for line in text.splitlines():
        s = line.strip()
        if s and not s.startswith('#'):
            return s
    return ''


dec = {}
for fn in sorted(os.listdir(DEC)):
    if not fn.endswith('.py'):
        continue
    txt = open(os.path.join(DEC, fn), encoding='utf-8', errors='replace').read()
    dec[fn] = (fp(txt), txt)

print('=== notebook cell order (code cells only) ===')
for i, c in enumerate(cells):
    if c.get('cell_type') != 'code':
        continue
    src = ''.join(c['source'])
    # match to a decoded file by a distinctive token
    best = None
    for fn, (f, txt) in dec.items():
        if len(txt) > 200 and f and f[:60] in src:
            best = fn
            break
    if best is None:
        for fn, (f, txt) in dec.items():
            key = None
            for tok in re.findall(r'_TAG = \'([^\']+)\'', txt) + re.findall(r'^def (\w+)', txt, re.M)[:1]:
                key = tok
                break
            if key and key in src:
                best = fn
                break
    head = ' | '.join([l.strip() for l in src.splitlines() if l.strip()][:1])[:80]
    print(f'{i:3d}  {best or "-":22s}  {head}'.encode('ascii', 'replace').decode('ascii'))
