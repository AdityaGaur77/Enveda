"""Does a second, independently computable channel improve the full-window rail?

The shipped rail re-orders only the leader-formula group with rr8. `rerank_rail.py` showed that the SAME rr8 score
over the WHOLE list is worth +0.033 MRR. This asks the follow-up: is rr8 alone the best score for that window, or does
fusing a second per-candidate signal that the appended cell can also compute (the pipeline's own fragmentation score
`frag_def`, the neural ensemble `nn_ens`, and mass accuracy `mass_ppm`) do better?

All comparisons are against the SHIPPED group rail on the same molecules (fix/break counted against it).

Deployability of the channels:
  frag_def  -- recomputable inside the cell with frag_rescore.score_molecule (same module the RR8 features already use)
  mass_ppm  -- recomputable from candidate SMILES + precursor m/z + adduct (test.parquet carries the adduct)
  nn_ens    -- NOT recomputable in the cell: it is the pipeline's neural score (needs its GPU model). Measured here
               only to see whether the headroom is even there; if it wins big, it would need the pipeline to export it.
"""
import io
import math
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd

C = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\bench_hard.parquet')
M = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\bench_hard_mols.parquet').set_index('mid')
cap = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\baseline_ranks.parquet'
                      ).set_index('mid').truth_in_cap

print('columns:', [c for c in C.columns if c in ('rr8', 'frag_def', 'frag_base', 'nn_ens', 'nn', 'nn_ctrl',
                                                 'eng', 'pop', 'mass_ppm', 'formula_lead')])


def z(v):
    v = np.asarray(v, float)
    s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else np.zeros_like(v)


def group_order(g):
    ens = 0.5 * z(g.nn.values) + 0.5 * z(g.nn_ctrl.values)
    base = z(ens) + 0.5 * z(g['pop'].values)
    b = np.argsort(-base, kind='stable')
    form = g.formula.values
    lead = form[b[0]]
    grp = np.array([i for i in b if form[i] == lead], int)
    new = list(b)
    if len(grp) >= 2:
        pos = np.empty(len(b), int)
        pos[b] = np.arange(len(b))
        slots = sorted(pos[i] for i in grp)
        fused = z([-math.log(pos[i] + 1) for i in grp]) + z(g.rr8.values[grp])
        reo = [grp[j] for j in np.argsort(-fused, kind='stable')]
        for s, i in zip(slots, reo):
            new[s] = i
    return np.array(new)


def full_order(order, score, alpha):
    n = len(order)
    if n < 2:
        return order
    pos = np.empty(n, int)
    pos[order] = np.arange(n)
    fused = z(-np.log(pos + 1.0)) + alpha * z(score)
    return np.argsort(-fused, kind='stable')


def rank_of(order, y):
    for i, j in enumerate(order):
        if y[j]:
            return i + 1
    return 99


rows = []
for mid, g in C.groupby('mid', sort=False):
    y = g.is_truth.values
    ship = group_order(g)
    r = dict(mid=mid, shipped=rank_of(ship, y))
    rr = g.rr8.values.astype(float)
    frag = g.frag_def.values.astype(float) if 'frag_def' in g else np.zeros(len(g))
    nn = g.nn_ens.values.astype(float) if 'nn_ens' in g else np.zeros(len(g))
    ppm = g.mass_ppm.values.astype(float) if 'mass_ppm' in g else np.zeros(len(g))
    ppmz = -np.log(np.abs(ppm) / 10.0 + 1.0) if 'mass_ppm' in g else np.zeros(len(g))
    score = {'rr8': rr}
    for b in (0.25, 0.5, 1.0):
        score['rr8+frag %g' % b] = rr + b * frag
        score['rr8+ppm %g' % b] = rr + b * ppmz
        score['rr8+nn %g' % b] = rr + b * nn
        score['frag %g' % b] = rr + b * frag + 0.0 * nn
    score['rr8+frag.5+nn.5'] = rr + 0.5 * frag + 0.5 * nn
    score['rr8+frag.5+ppm.5'] = rr + 0.5 * frag + 0.5 * ppmz
    for name, sc in score.items():
        for a in (1.0, 1.5):
            r['%s a%g' % (name, a)] = rank_of(full_order(ship, sc, a), y)
    rows.append(r)
R = pd.DataFrame(rows).set_index('mid').join(cap)
R = R[R.truth_in_cap == True]

print('\nn =', len(R))
print('%-22s %6s %6s %6s %6s %6s' % ('rail', 'top1', 'top5', 'mrr', 'fix', 'break'))
ship = R.shipped.values
for c in R.columns:
    if c == 'shipped':
        continue
    s = R[c].values
    mrr = np.where(s <= 25, 1.0 / s, 0.0).mean()
    t1 = s == 1
    print('%-22s %6.3f %6.3f %6.3f %6d %6d' % (c, t1.mean(), (s <= 5).mean(), mrr,
                                               int((t1 & (ship != 1)).sum()), int(((~t1) & (ship == 1)).sum())))
s = ship
print('%-22s %6.3f %6.3f %6.3f' % ('shipped (reference)', (s == 1).mean(), (s <= 5).mean(),
                                   np.where(s <= 25, 1.0 / s, 0.0).mean()))
