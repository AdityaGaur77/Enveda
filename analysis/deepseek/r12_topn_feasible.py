"""Idea 3 (26-40 rescue) feasibility on p531s.

Q1: does the p531s lineage ever hand cell_37 a list with >25 candidates?
Q2: what did the topn bench (work/lamleak/bench40.json) actually contain, and
    does the kz notebook's upstream produce >25 rows?
"""
import json
import os
import re

print('=== Q1: p531s decoded cells that could produce >25 rows ===')
import glob
for p in sorted(glob.glob(r'analysis/outside/p531s_decoded/cell_*.py')):
    txt = open(p, encoding='utf-8', errors='replace').read()
    hits = []
    for i, line in enumerate(txt.splitlines(), 1):
        if re.search(r'\[:\s*(2[6-9]|[3-9]\d|1\d\d)\]', line) or re.search(r'\bcap\s*=\s*(2[6-9]|[3-9]\d)\b', line):
            hits.append((i, line.strip()[:110]))
    if hits:
        print(' ', os.path.basename(p), hits[:4])

print()
print('=== Q2a: lamleak bench40 ===')
for cand in (r'analysis/deepseek/work/lamleak/bench40.json', r'analysis/deepseek/work/lamleak/bench.json'):
    print(' ', cand, 'exists =', os.path.isfile(cand))

print()
print('=== Q2b: kz notebook - how long are the candidate lists it feeds the fusion cell? ===')
kz = r'kaggle/p514-kz/casmi26-p514-kz.ipynb'
raw = open(kz, encoding='utf-8', errors='replace').read()
nb = json.loads(raw)
cells = nb.get('cells', [])
print('  cells:', len(cells))
# find the fusion cell (contains _formulas_by_mid and rerank_multi)
hits = []
for i, c in enumerate(cells):
    src = ''.join(c.get('source', []))
    if 'rerank_multi' in src and '_formulas_by_mid' in src:
        hits.append(i)
print('  fusion cell indices:', hits)
for i in hits:
    src = ''.join(cells[i].get('source', []))
    # print lines that build the candidate list
    for ln in src.splitlines():
        if re.search(r'_cands\b.*=|_cands\[|join\(|_top25|out\[:|cands\[:|\[:25\]|\[:40\]', ln):
            print('   L:', ln.strip()[:140])
