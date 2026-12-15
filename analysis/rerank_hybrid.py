"""Hybrid: the fused full-window rail, then a precision guard on the rank-1 it produces.

Two rails are tested on top of `rr8full` (fused, alpha 1.0):
  A) guard : after the fused reorder, if the new leader's rr8 is not above the best remaining challenger by `delta`
             (within-list z), restore the shipped leader. i.e. accept the fused swap only when it is confident.
  B) floor : forbid any candidate with rr8 <= leader's rr8 from passing the leader (position prior may still order
             the rest freely).
Reported per molecule against the shipped group rail, on the 2,842 bench molecules with the truth in the cap.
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


G = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
rows = []
for mid, g in C.groupby('mid', sort=False):
    y = g.is_truth.values
    ship = group_order(g)
    rr = g.rr8.values.astype(float)
    zz = z(rr)
    fu = fused_order(ship, rr)
    r = dict(mid=mid, shipped=rank_of(ship, y), fused=rank_of(fu, y))
    newlead = fu[0]
    best_ch = fu[1] if len(fu) > 1 else None
    for d in G:
        # A) guard: keep the fused leader only if it leads the best remaining challenger by delta
        o = fu
        if best_ch is not None and zz[newlead] - zz[best_ch] < d:
            o = ship
        r['guard %g' % d] = rank_of(o, y)
        # B) floor: re-run the fused rail but block candidates at/below the shipped leader's rr8 from crossing it
        pos = np.empty(len(ship), int)
        pos[ship] = np.arange(len(ship))
        fused = z(-np.log(pos + 1.0)) + zz
        fused[(rr <= rr[ship[0]]) & (np.arange(len(rr)) != ship[0])] = -1e9
        r['floor %g' % d] = rank_of(np.argsort(-fused, kind='stable'), y)
    rows.append(r)
R = pd.DataFrame(rows).set_index('mid').join(cap)
R = R[R.truth_in_cap == True]

print('n =', len(R))
print('%-10s %6s %6s %6s %6s %6s' % ('rail', 'top1', 'top5', 'mrr', 'fix', 'break'))
ship = R.shipped.values
for c in ('shipped', 'fused'):
    s = R[c].values
    mrr = np.where(s <= 25, 1.0 / s, 0.0).mean()
    t1 = s == 1
    print('%-10s %6.3f %6.3f %6.3f %6d %6d' % (c, t1.mean(), (s <= 5).mean(), mrr,
                                               int((t1 & (ship != 1)).sum()), int(((~t1) & (ship == 1)).sum())))
for c in [c for c in R.columns if c.startswith(('guard ', 'floor '))]:
    s = R[c].values
    mrr = np.where(s <= 25, 1.0 / s, 0.0).mean()
    t1 = s == 1
    print('%-10s %6.3f %6.3f %6.3f %6d %6d' % (c, t1.mean(), (s <= 5).mean(), mrr,
                                               int((t1 & (ship != 1)).sum()), int(((~t1) & (ship == 1)).sum())))
