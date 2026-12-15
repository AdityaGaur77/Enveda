"""Idea 3 (26-40 rescue) feasibility on p531s -- final check.

Q1: in the p531s notebook, which cell index holds pxm_merge (the final layer
    that truncates rows to 25) and which holds the e160 fusion?  If the 25-cap
    runs BEFORE the fusion, the fusion can never see a 26th candidate.
Q2: what row lengths does cell_36 (the snapshot taken right before the overlay,
    i.e. exactly what e160 reads) contain?
Q3: how long are the real 400-row local pipeline outputs? (already measured:
    max 25) -- re-confirm the ones that came out of the p531s-stack reruns.
"""
import json
import os
import re

NB = r'kaggle/p531s/casmi26-p531s.ipynb'
nb = json.loads(open(NB, encoding='utf-8', errors='replace').read())
cells = nb['cells']

print('=== Q1: p531s notebook cell index of each key stage ===')
marks = {
    'pxm_merge(final layer, caps at 25)': ['pxm_merge', '_pxm_main'],
    'e160 fusion (6-model, KEEP1)': ['_run_e143', 'rerank_multi'],
    'STRAT': ['STRAT_ON'],
    'C2 swap': ['_c2_run', 'C2_CAP'],
    'snapshot before overlay': ['submission_pre_overlay'],
}
for i, c in enumerate(cells):
    src = ''.join(c.get('source', []))
    for name, toks in marks.items():
        if all(t in src for t in toks):
            print(f'  nb cell {i:3d}  {name}')

print()
print('=== Q2: local snapshot artefacts (what e160 reads) row lengths ===')
import glob
import pandas as pd
for p in sorted(glob.glob(r'analysis/**/submission_pre_overlay.csv', recursive=True))[:5] + \
         sorted(glob.glob(r'analysis/**/submission_pre_e160.csv', recursive=True))[:5] + \
         sorted(glob.glob(r'analysis/**/submission_before_strat*.csv', recursive=True))[:5]:
    try:
        d = pd.read_csv(p, dtype=str, keep_default_na=False)
    except Exception as e:
        print(' ', p, 'ERR', repr(e)[:60])
        continue
    col = 'smiles' if 'smiles' in d.columns else d.columns[1]
    lens = [len([s for s in (x or '').split(';') if s]) for x in d[col]]
    print(f'  {p}  rows={len(lens)} max={max(lens)} min={min(lens)} n>25={sum(1 for x in lens if x > 25)}')

print()
print('=== Q3: the e160 cell source, the exact lines that bound the window ===')
E = r'analysis/outside/p531s_decoded/cell_37_dec0.py'
lines = open(E, encoding='utf-8', errors='replace').read().splitlines()
for i in (289, 290, 291, 292, 296, 297, 722, 736, 737, 738, 801, 802, 817, 818, 819, 820, 821, 829):
    if i - 1 < len(lines):
        print(f'  {i:4d}: {lines[i-1].rstrip()[:150]}')
