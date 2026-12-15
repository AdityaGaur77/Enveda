"""Two feasibility checks for the two surviving ideas.

(a) eng_lists.json / candidate_audit: does the deployed engine hold MORE than 25
    candidates per molecule (so that a 26-40 rescue has real headroom on p531s)?
(b) is prvsiyan's `rank_features()` available anywhere locally (needed to build
    the same 31 features for our own 25-lists)?
"""
import json
import os
import glob
import pandas as pd

print('=' * 90)
print('(a) engine artefacts in the real Kaggle output')
P = r'analysis/deepseek/p524_kaggle_out'
for name in ('eng_lists.json', 'vt_lists.json', 'analog_cands.json'):
    p = os.path.join(P, name)
    if not os.path.isfile(p):
        print(' ', name, 'MISSING')
        continue
    d = json.load(open(p, encoding='utf-8'))
    print(' ', name, 'type', type(d).__name__, 'len', len(d))
    k0 = next(iter(d))
    v0 = d[k0]
    if isinstance(v0, dict):
        print('     entry keys:', list(v0))
        for kk, vv in v0.items():
            if isinstance(vv, (list, tuple)):
                print('       %-12s list len %d' % (kk, len(vv)))
            elif isinstance(vv, dict):
                print('       %-12s dict len %d' % (kk, len(vv)))
            else:
                print('       %-12s %s' % (kk, str(vv)[:60]))
    else:
        print('     first value type:', type(v0).__name__)

# how many candidates per molecule does the engine list hold?
p = os.path.join(P, 'eng_lists.json')
if os.path.isfile(p):
    d = json.load(open(p, encoding='utf-8'))
    lens = []
    for k, v in d.items():
        if isinstance(v, dict):
            for kk in ('smiles', 'cands', 'keys'):
                if isinstance(v.get(kk), (list, tuple)):
                    lens.append(len(v[kk]))
                    break
        elif isinstance(v, (list, tuple)):
            lens.append(len(v))
    if lens:
        import statistics
        print('   per-molecule engine list length: n=%d min=%d median=%d max=%d ; >25: %d ; >=40: %d' % (
            len(lens), min(lens), int(statistics.median(lens)), max(lens),
            sum(1 for x in lens if x > 25), sum(1 for x in lens if x >= 40)))

for f in ('candidate_audit.csv', 'analog_audit.csv'):
    p = os.path.join(P, f)
    if os.path.isfile(p):
        d = pd.read_csv(p)
        print(' ', f, d.shape, list(d.columns)[:14])

print()
print('=' * 90)
print('(b) rank_features() source availability')
hits = []
for root, dirs, files in os.walk('ext'):
    for fn in files:
        if fn.endswith(('.py', '.md', '.txt', '.json')):
            p = os.path.join(root, fn)
            try:
                t = open(p, encoding='utf-8', errors='replace').read()
            except Exception:
                continue
            if 'rank_features' in t or 'rank_train' in t:
                hits.append(p)
print(' files mentioning rank_features/rank_train:', hits[:20], '(n=%d)' % len(hits))
for p in hits[:6]:
    t = open(p, encoding='utf-8', errors='replace').read()
    for i, ln in enumerate(t.splitlines(), 1):
        if 'rank_features' in ln or 'rank_train' in ln:
            print('   %s:%d: %s' % (p, i, ln.strip()[:140]))
