# Noise control: paired MRR delta (each - stock) on molecules whose PLANS are identical
# (single-CE-only spectra) = pure run-to-run numerical noise, since batch composition differs between runs.
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
ROOT = Path(r'C:/Users/adity/Downloads/Enveda')
B = ROOT / 'work/isobench'
bench = json.load(open(B / 'bench.json'))
S = {}
for f in ('scores_glacier.json', 'scores_glacier_each.json'):
    S.update(json.load(open(B / f)))
msg = pd.read_csv(ROOT / 'ext/massspecgym/MassSpecGym.tsv', sep='\t')
msg_train = set(msg.inchikey.str[:14][msg.fold == 'train'])


def rr(v, ti):
    s = np.nan_to_num(np.asarray(v, float), nan=-1e9)
    t = s[ti]
    return 1 / (1 + int((s > t).sum() + (s[np.arange(len(s)) != ti] == t).sum()))


def delta(sel, a, b):
    ds = []
    for m in bench:
        if len(m['cands']) < 2 or not sel(m):
            continue
        ces = set()
        for sp in m['spectra']:
            v = [float(x) for x in (sp.get('ce_ev') or []) if np.isfinite(float(x))]
            if len(v) > 1:
                ces.add(tuple(sorted(set(v))))
        da = S[a].get(m['mid'], {}) or {}
        db = S[b].get(m['mid'], {}) or {}
        va = np.array([np.nan if da.get(c['smiles']) is None else da[c['smiles']] for c in m['cands']], float)
        vb = np.array([np.nan if db.get(c['smiles']) is None else db[c['smiles']] for c in m['cands']], float)
        if not np.isfinite(va).any() and not np.isfinite(vb).any():
            continue
        ds.append(rr(vb, next(i for i, c in enumerate(m['cands']) if c['truth'])) -
                  rr(va, next(i for i, c in enumerate(m['cands']) if c['truth'])))
    return np.array(ds)


single = lambda m: not any(
    len([float(x) for x in (sp.get('ce_ev') or []) if np.isfinite(float(x))]) > 1 for sp in m['spectra'])
multi = lambda m: any(
    len([float(x) for x in (sp.get('ce_ev') or []) if np.isfinite(float(x))]) > 1 for sp in m['spectra'])
clean = lambda m: m['key'] not in msg_train

for label, sel, a, b in [
        ('NOISE CONTROL single-CE-only leak-free (plans identical)', lambda m: single(m) and clean(m),
         'glacier_stock', 'glacier_each_stock'),
        ('SIGNAL multi-CE leak-free (plan really differs)', lambda m: multi(m) and clean(m),
         'glacier_stock', 'glacier_each_stock'),
        ('NOISE CONTROL single-CE-only leak-free ft2', lambda m: single(m) and clean(m),
         'glacier_ft2', 'glacier_each_ft2'),
        ('SIGNAL multi-CE leak-free ft2', lambda m: multi(m) and clean(m),
         'glacier_ft2', 'glacier_each_ft2')]:
    d = delta(sel, a, b)
    ch = int((d != 0).sum())
    s = f'{label}: n={len(d)}, changed={ch}, mean dMRR {d.mean():+.4f}' if len(d) else f'{label}: n=0'
    if ch and len(d):
        rng = random.Random(0)
        bs = np.array([np.mean([d[rng.randrange(len(d))] for _ in range(len(d))]) for _ in range(4000)])
        s += f', wins {int((d > 0).sum())}/losses {int((d < 0).sum())}, 90% CI [{np.percentile(bs, 5):+.4f}, {np.percentile(bs, 95):+.4f}]'
    print(s, flush=True)
