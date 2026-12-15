"""Rank-1-only rail: promote the best-rr8 challenger only when it beats the leader by a margin.

The fused full-window rail (`rr8full`) spends its movement on the whole list, and ranks 2-25 are worth ~0.001 of the
score, so the only thing that pays is the top-1 swap. This tests the sharpest form of that: leave the shipped order
alone except for a single decision per molecule --

    c* = argmax rr8 over non-leader candidates;  if rr8[c*] - rr8[leader] > delta  ->  c* goes to rank 1

with `delta` swept in raw rr8 units and in within-list z units. Compared against the shipped group rail and against
`rr8full` (alpha 1.0) on the same molecules, with fixes and breaks counted.
"""
import io
import math
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd

C = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\bench_hard.parquet')
cap = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\baseline_ranks.parquet'
                      ).set_index('mid').truth_in_cap


def z(v):
    v = np.asarray(v, float)
    s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else np.zeros_like(v)


def group_order(g):
    ens = 0.5 * z(g.nn.values) + 0.5 * z(g.nn_ctrl.values)
    base = z(ens) + 0.5 * z(g['pop'].values)
    b = np.argsort(-base, kind='stable')
    form = g.formula.values
    grp = np.array([i for i in b if form[i] == form[b[0]]], int)
    new = list(b)
    if len(grp) >= 2:
        pos = np.empty(len(b), int)
        pos[b] = np.arange(len(b))
        slots = sorted(pos[i] for i in grp)
        fused = z([-math.log(pos[i] + 1) for i in grp]) + z(g.rr8.values[grp])
        for s, i in zip(slots, [grp[j] for j in np.argsort(-fused, kind='stable')]):
            new[s] = i
    return np.array(new)


def fused_order(order, score, alpha=1.0):
    pos = np.empty(len(order), int)
    pos[order] = np.arange(len(order))
    return np.argsort(-(z(-np.log(pos + 1.0)) + alpha * z(score)), kind='stable')


def rank_of(order, y):
    for i, j in enumerate(order):
        if y[j]:
            return i + 1
    return 99


DELTAS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5]
ZD = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]

rows = []
for mid, g in C.groupby('mid', sort=False):
    y = g.is_truth.values
    ship = group_order(g)
    rr = g.rr8.values.astype(float)
    r = dict(mid=mid, shipped=rank_of(ship, y), fused=rank_of(fused_order(ship, rr), y))
    rr_ship = rr[ship]
    zz = z(rr)
    if len(ship) < 2:
        for tag, grid in (('raw', DELTAS), ('z', ZD)):
            for d in grid:
                r['%s %g' % (tag, d)] = r['shipped']
        rows.append(r)
        continue
    for tag, vec, grid in (('raw', rr, DELTAS), ('z', zz, ZD)):
        for d in grid:
            lead = vec[ship[0]]
            rest = ship[1:]
            j = rest[int(np.argmax(vec[rest]))]
            new = ship
            if vec[j] - lead > d:
                new = np.concatenate([[j], [k for k in ship if k != j]])
            r['%s %g' % (tag, d)] = rank_of(new, y)
    rows.append(r)
R = pd.DataFrame(rows).set_index('mid').join(cap)
R = R[R.truth_in_cap == True]

print('n =', len(R))
print('%-12s %6s %6s %6s %6s %6s' % ('rail', 'top1', 'top5', 'mrr', 'fix', 'break'))
ship = R.shipped.values
for c in ('shipped', 'fused'):
    s = R[c].values
    mrr = np.where(s <= 25, 1.0 / s, 0.0).mean()
    t1 = s == 1
    print('%-12s %6.3f %6.3f %6.3f %6d %6d' % (c, t1.mean(), (s <= 5).mean(), mrr,
                                               int((t1 & (ship != 1)).sum()), int(((~t1) & (ship == 1)).sum())))
for c in [c for c in R.columns if c.startswith(('raw ', 'z '))]:
    s = R[c].values
    mrr = np.where(s <= 25, 1.0 / s, 0.0).mean()
    t1 = s == 1
    print('%-12s %6.3f %6.3f %6.3f %6d %6d' % (c, t1.mean(), (s <= 5).mean(), mrr,
                                               int((t1 & (ship != 1)).sum()), int(((~t1) & (ship == 1)).sum())))
