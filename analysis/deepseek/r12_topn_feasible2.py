"""Idea 3 (26-40 rescue) feasibility, part 2.

(a) What does work/lamleak/bench40.json actually contain -- how many candidates
    per molecule?  Is it a synthetic list built by lamleak_build.build(40)?
(b) In the kz notebook, how long are the real _all_cands_by_mid lists (does the
    upstream ever emit >25 rows), i.e. is `_cands[:40]` reachable?
(c) In p531s, what is the true notebook execution order of cell_14 (final layer)
    vs cell_37 (e160 fusion) vs cell_41 (C2 swap)?
"""
import json
import os
import re

print('=== (a) lamleak bench40 ===')
for p in (r'analysis/deepseek/work/lamleak/bench40.json', r'analysis/deepseek/work/lamleak/bench.json'):
    if not os.path.isfile(p):
        print(' ', p, 'MISSING')
        continue
    d = json.load(open(p, encoding='utf-8'))
    print(' ', p, 'type', type(d).__name__, 'len', len(d))
    if isinstance(d, dict):
        k0 = list(d)[0]
        v0 = d[k0]
        print('    keys of one entry:', list(v0)[:12] if isinstance(v0, dict) else type(v0).__name__)
        if isinstance(v0, dict):
            for kk in list(v0)[:12]:
                vv = v0[kk]
                if isinstance(vv, list):
                    print(f'      {kk}: list len {len(vv)}')
                else:
                    print(f'      {kk}: {str(vv)[:70]}')
    elif isinstance(d, list):
        print('    first item keys:', list(d[0])[:12] if isinstance(d[0], dict) else type(d[0]).__name__)
        if isinstance(d[0], dict):
            for kk in list(d[0])[:12]:
                vv = d[0][kk]
                if isinstance(vv, list):
                    print(f'      {kk}: list len {len(vv)}')
                else:
                    print(f'      {kk}: {str(vv)[:70]}')

print()
print('=== (b) kz upstream: how is _all_cands_by_mid built? ===')
kz = r'kaggle/p514-kz/casmi26-p514-kz.ipynb'
nb = json.loads(open(kz, encoding='utf-8', errors='replace').read())
cells = nb.get('cells', [])
for i, c in enumerate(cells):
    src = ''.join(c.get('source', []))
    if '_all_cands_by_mid' in src and '_cands = _all_cands_by_mid.get' not in src:
        for ln in src.splitlines():
            if '_all_cands_by_mid' in ln or re.search(r'\[:\s*\d+\]', ln) and 'cand' in ln.lower():
                print(f'  cell {i}: {ln.strip()[:150]}')
print('  --- the cell that defines _all_cands_by_mid (last assignment) ---')
for i, c in enumerate(cells):
    src = ''.join(c.get('source', []))
    if '_all_cands_by_mid' in src and ' = ' in src:
        for ln in src.splitlines():
            if '_all_cands_by_mid' in ln and '=' in ln and '.get(' not in ln:
                print(f'  cell {i}: {ln.strip()[:160]}')

print()
print('=== (c) p531s notebook cell order: locate cell_14 / cell_37 / cell_41 bodies ===')
p531 = r'kaggle/p531s/casmi26-p531s.ipynb'
nb2 = json.loads(open(p531, encoding='utf-8', errors='replace').read())
cells2 = nb2.get('cells', [])
print('  total cells:', len(cells2))
for i, c in enumerate(cells2):
    src = ''.join(c.get('source', []))
    tag = []
    if '_pxm_main' in src:
        tag.append('pxm_merge/final-layer')
    if '_run_e143' in src:
        tag.append('e160-fusion')
    if '_c2_run' in src:
        tag.append('C2-swap')
    if '_STRAT_ON' in src or 'STRAT_ON' in src:
        tag.append('STRAT')
    if 'SUBMISSION READY' in src:
        tag.append('prints SUBMISSION READY')
    if tag:
        print(f'  nb cell {i}: {tag}')
