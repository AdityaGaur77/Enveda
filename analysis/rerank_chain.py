"""End-to-end simulation of the proposed arm: keep the shipped overlay, then re-order its OUTPUT over the full list.

Cell 26 writes submission.csv = base order (z(nn_ens) + 0.5 z(pop)) with the leader-formula group re-ordered by
RR8. The proposed appended cell then takes THAT list and re-orders every candidate by
    z(-log pos in that list) + alpha * z(rr8)
which is exactly the shipped `rerank_list` with `frozen={}` and the group replaced by the whole list.

This measures the chain, not an idealised version of it, and reports the only two numbers the LB pays for:
  P(a wrong top-1 becomes right)  and  P(a right top-1 becomes wrong).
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


def z(v):
    v = np.asarray(v, float)
    s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else np.zeros_like(v)


def order_rank(order, y):
    for i, j in enumerate(order):
        if y[j]:
            return i + 1
    return 99


def rerank(order, scores, alpha):
    """shipped rerank_list semantics on an explicit order, no freeze."""
    pos = np.empty(len(order), int)
    pos[order] = np.arange(len(order))
    base = z(-np.log(pos + 1))
    rr = z(scores)
    fused = base + alpha * rr
    return np.argsort(-fused, kind='stable')


rows = []
for mid, g in C.groupby('mid', sort=False):
    y = g.is_truth.values
    ens = 0.5 * z(g.nn.values) + 0.5 * z(g.nn_ctrl.values)
    base = z(ens) + 0.5 * z(g['pop'].values)
    b = np.argsort(-base, kind='stable')
    form = g.formula.values
    lead = form[b[0]]
    grp = np.array([i for i in b if form[i] == lead])
    # ---- shipped rail: group members re-ordered inside their slots
    new = list(b)
    if len(grp) >= 2:
        pos = np.empty(len(b), int)
        pos[b] = np.arange(len(b))
        slots = sorted(pos[i] for i in grp)
        fused = z([-math.log(pos[i] + 1) for i in grp]) + 1.0 * z(g.rr8.values[grp])
        reo = [grp[j] for j in np.argsort(-fused, kind='stable')]
        for s, i in zip(slots, reo):
            new[s] = i
    shipped = np.array(new)
    # ---- appended cell: full-window re-order of the shipped output
    r = dict(mid=mid, shipped=order_rank(shipped, y))
    for a in (0.75, 1.0, 1.25, 1.5, 2.0):
        r['chain_a%s' % a] = order_rank(rerank(shipped, g.rr8.values, a), y)
    rows.append(r)
R = pd.DataFrame(rows).set_index('mid').join(M[['stratum']]).join(cap)
R = R[R.truth_in_cap == True]

print('n =', len(R))
print('%-10s %6s %6s %6s %6s %6s' % ('variant', 'top1', 'top5', 'mrr', 'fix', 'break'))
for c in R.columns:
    if c != 'shipped' and not c.startswith('chain_'):
        continue
    s = R[c].values
    a = np.where(s <= 25, 1.0 / s, 0.0)
    t1 = s == 1
    fix = int(((t1) & (R.shipped.values != 1)).sum())
    brk = int(((~t1) & (R.shipped.values == 1)).sum())
    print('%-10s %6.3f %6.3f %6.3f %6d %6d' % (c, t1.mean(), (s <= 5).mean(), a.mean(), fix, brk))
print('shipped top1 count', int((R.shipped == 1).sum()), 'of', len(R))
print('\nby stratum, chain_a1.0')
for st in ('np', 'tims'):
    s = R[R.stratum == st]
    for c in ('shipped', 'chain_a1.0', 'chain_a1.5'):
        x = s[c].values
        a = np.where(x <= 25, 1.0 / x, 0.0)
        print('  %-4s %-10s top1 %.3f mrr %.3f' % (st, c, (x == 1).mean(), a.mean()))
