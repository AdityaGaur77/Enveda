# Why do 'glacier' and 'glacier_each' differ on single-CE-only molecules? Quantify the per-candidate deltas.
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(r'C:/Users/adity/Downloads/Enveda')
B = ROOT / 'work/isobench'
bench = json.load(open(B / 'bench.json'))
S = {}
for f in ('scores_glacier.json', 'scores_glacier_each.json'):
    S.update(json.load(open(B / f)))

deltas = []
examples = []
for m in bench:
    ces = set()
    for sp in m['spectra']:
        v = [float(x) for x in (sp.get('ce_ev') or []) if np.isfinite(float(x))]
        if len(v) > 1:
            ces.add(tuple(sorted(set(v))))
    if ces:
        continue
    for pair in (('glacier_stock', 'glacier_each_stock'), ('glacier_ft2', 'glacier_each_ft2')):
        a = S[pair[0]].get(m['mid'], {}) or {}
        b = S[pair[1]].get(m['mid'], {}) or {}
        for k in set(a) | set(b):
            va, vb = a.get(k), b.get(k)
            if va is None and vb is None:
                continue
            if va is None or vb is None:
                deltas.append(np.nan)
                if len(examples) < 5:
                    examples.append((m['mid'], pair[0], k[:40], va, vb))
            else:
                deltas.append(float(va) - float(vb))
d = np.asarray([x for x in deltas if np.isfinite(x)])
print(f'single-CE-only candidate deltas: n={len(deltas)}, finite={len(d)}, '
      f'max|d|={np.abs(d).max() if len(d) else 0:.2e}, n_nonzero(>1e-9)={int((np.abs(d) > 1e-9).sum())}')
print('None-vs-value mismatches:', int(np.isnan(deltas).sum()), examples[:5])
