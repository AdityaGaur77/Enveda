"""Idea 3 (26-40 rescue) feasibility on p531s -- THE decisive check.

cell_37_dec0.py (e160 fusion) reads submission.csv and keeps `_cands[25:]`
(the tail beyond 25) in two places:
    L737  _ranked = [_top25[j] for j in _ord_fc] + _cands[25:]
    L829  _new_preds.append(_sep.join(_reord + _cands[25:]))
so the fusion cell *tolerates* rows longer than 25.  The question is whether any
upstream stage ever EMITS such a row.  If not, widening the fusion window from
25 to 40 is a strict no-op and the whole topn arm cannot be shipped on p531s.

Evidence sources:
  (1) every decoded p531s cell: where candidate rows are built/written and what cap
      is applied;
  (2) every real submission artefact in the repo: max row length;
  (3) the same question for the kz notebook that topn.md's patch targets.
"""
import csv
import glob
import json
import os
import re

print('=== (1) p531s decoded cells: row-length caps ===')
DEC = r'analysis/outside/p531s_decoded'
for fn in sorted(os.listdir(DEC)):
    if not fn.endswith('.py'):
        continue
    txt = open(os.path.join(DEC, fn), encoding='utf-8', errors='replace').read()
    rows = []
    for i, line in enumerate(txt.splitlines(), 1):
        s = line.strip()
        # a row-length cap on a candidate list
        if re.search(r'\[:\s*25\s*\]', s) or re.search(r'between\(1,\s*25\)', s) or re.search(r'len\([^)]*\)\s*>=\s*25', s):
            rows.append((i, s[:105]))
        if re.search(r'\[:\s*(2[6-9]|[3-9]\d)\]', s) and 'cand' in s.lower():
            rows.append((i, 'OVER25 ' + s[:100]))
    if rows:
        print(f'-- {fn}')
        for i, s in rows[:8]:
            print(f'   {i}: {s}')

print()
print('=== (2) real submission artefacts in the repo: max row length ===')
worst = 0
for p in glob.glob('analysis/**/*.csv', recursive=True):
    try:
        with open(p, newline='', encoding='utf-8', errors='replace') as fh:
            rd = csv.DictReader(fh)
            if not rd.fieldnames:
                continue
            col = next((c for c in ('smiles', 'predicted_smiles') if c in rd.fieldnames), None)
            if col is None:
                continue
            mx = 0
            n = 0
            for row in rd:
                raw = (row.get(col) or '').strip()
                if not raw:
                    continue
                n += 1
                sep = ';' if ';' in raw else (' ' if ' ' in raw else None)
                k = len([x for x in raw.split(sep) if x.strip()]) if sep else 1
                mx = max(mx, k)
            if n and mx > worst:
                worst = mx
                print(f'   {p}: rows={n} max={mx}  <-- longest so far')
    except Exception:
        pass
print('   LONGEST ROW ANYWHERE IN analysis/**/*.csv =', worst)

print()
print('=== (3) kz notebook (topn.md patch target): can its rows exceed 25? ===')
kz = r'kaggle/p514-kz/casmi26-p514-kz.ipynb'
nb = json.loads(open(kz, encoding='utf-8', errors='replace').read())
cells = nb.get('cells', [])
cap_lines, over_lines = [], []
for i, c in enumerate(cells):
    src = ''.join(c.get('source', []))
    for ln in src.splitlines():
        s = ln.strip()
        if re.search(r'\[:\s*25\s*\]', s) or re.search(r'between\(1,\s*25\)', s) or re.search(r'len\([^)]*\)\s*>=\s*25', s):
            cap_lines.append((i, s[:110]))
        if re.search(r'\[:\s*(2[6-9]|[3-9]\d)\]', s) and ('cand' in s.lower() or 'smis' in s.lower() or 'out' in s.lower()):
            over_lines.append((i, s[:110]))
print('   25-caps found:', len(cap_lines))
for i, s in cap_lines[:14]:
    print(f'     cell {i}: {s}')
print('   >25 candidate slices found:', len(over_lines))
for i, s in over_lines[:14]:
    print(f'     cell {i}: {s}')
