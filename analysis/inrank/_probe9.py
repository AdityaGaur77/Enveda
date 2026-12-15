"""Scratch probe 9: falsifier - where does the truth sit by fpnet_score in the PubChem window?
Computes the headroom a better spectrum->FP encoder could actually buy on the panel's dbdrop scenario.
Not a deliverable."""
import os
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, 'ext', 'dmitriigluzdov__casmi26-natural-product-panel-benchmark')

pc = pd.read_parquet(os.path.join(D, 'pubchem_candidates.parquet'),
                     columns=['molecule', 'fpnet_score', 'is_truth', 'in_pool',
                              'log_substances', 'log_pubmed', 'scorer_key', 'connectivity'])
print('rows', len(pc), 'molecules', pc.molecule.nunique())

pc['pop'] = pc.log_substances.astype(np.float64) + pc.log_pubmed.astype(np.float64)
rows = []
for mol, g in pc.groupby('molecule', observed=True):
    g = g[np.isfinite(g.fpnet_score)]
    if not g.is_truth.any():
        rows.append(dict(molecule=mol, n=len(g), rank_fp=np.inf, rank_pop=np.inf, reachable=False))
        continue
    # dedupe by identity exactly like the notebook: one guess per scored identity
    ident = np.where(g.scorer_key != '', g.scorer_key, g.connectivity)
    first = ~pd.Series(ident).duplicated().values
    gg = g[first]
    s = gg.fpnet_score.values.astype(np.float64)
    t = gg.is_truth.values
    order = np.argsort(-s, kind='stable')
    pos = np.flatnonzero(t[order])
    rank = int(pos[0]) + 1 if len(pos) else np.inf
    # best non-truth score and the score of the truth
    st = float(s[t].max()) if t.any() else np.nan
    sn = float(s[~t].max()) if (~t).any() else np.nan
    rows.append(dict(molecule=mol, n=len(gg), rank_fp=rank, truth_score=st, best_other=sn,
                     reachable=True))

r = pd.DataFrame(rows).sort_values('molecule')
reach = r[r.reachable]
print('reachable molecules (truth in PubChem window):', len(reach), '/', len(r))
print('n candidates per window: p50 %d p90 %d' % (reach.n.median(), np.percentile(reach.n, 90)))
for k in (1, 5, 25, 100, 1000, 5000):
    print('  truth within fpnet-score top %-5d : %3d  (%.3f)' % (k, (reach.rank_fp <= k).sum(), (reach.rank_fp <= k).mean()))
print()
print('MRR@25 of the raw fpnet score alone (PubChem channel): %.4f' %
      np.mean([1.0 / x if x <= 25 else 0.0 for x in reach.rank_fp]))
print('top-1 of the raw fpnet score alone:                     %.3f' % (reach.rank_fp == 1).mean())
print()
print('rank_fp quantiles:', np.percentile(reach.rank_fp, [10, 25, 50, 75, 90]))
print()
print('ORACLE ceiling: if the encoder were perfect, the PubChem channel MRR@25 would be 1.000')
print('Incumbent merged dbdrop MRR@25 on this panel = 0.718 (README).')
missing = len(r) - len(reach)
print('molecules whose truth is NOT in the PubChem window at all: %d (unreachable by ANY encoder)' % missing)
