"""Sparse-writer fusion test: the realistic public-notebook case.

In the bench run above, two lines that differ by one rank-1 writer disagree on 25% of molecules.
Real public 0.511 lines disagree much less (they share the frozen bundle and differ by one gate that
fires on a few percent). This script applies the same writer on a random fraction f of molecules and
asks whether RRF / a cross-rank promotion still helps at f = 2, 5, 10, 25%.

Run: py -3.11 -I -X utf8 analysis/deepseek/fusion_sparse.py
"""
import sys
import io
import math

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd

R = r'C:\Users\adity\Downloads\Enveda'
C = pd.read_parquet(R + r'\work\hardbench\bench_hard.parquet')
cap = pd.read_parquet(R + r'\work\hardbench\baseline_ranks.parquet').set_index('mid')


def z(v):
    v = np.asarray(v, float)
    s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else np.zeros_like(v)


def build(g):
    n = len(g)
    nn = np.nan_to_num(g.nn.values.astype(float), nan=-1e30)
    ctrl = np.nan_to_num(g.nn_ctrl.values.astype(float), nan=-1e30)
    pop = np.nan_to_num(g['pop'].values.astype(float), nan=0.0)
    A = np.argsort(-(z(0.5 * z(nn) + 0.5 * z(ctrl)) + 0.5 * z(pop)), kind='stable')
    form = g.formula.values
    lead = form[A[0]]
    grp = np.array([i for i in A if form[i] == lead], int)
    rail = list(A)
    if len(grp) >= 2:
        pos = np.empty(n, int)
        pos[A] = np.arange(n)
        slots = sorted(pos[i] for i in grp)
        fused = z([-math.log(pos[i] + 1) for i in grp]) + z(g.rr8.values[grp])
        for s, i in zip(slots, [grp[j] for j in np.argsort(-fused, kind='stable')]):
            rail[s] = i
    return A, np.array(rail)


def sc(order, y):
    p = np.where(y[order] == 1)[0]
    if len(p) == 0:
        return 0, 0.0
    r = int(p[0]) + 1
    return (1 if r == 1 else 0), (1.0 / r if r <= 25 else 0.0)


def rrf(oa, ob, off=3.0):
    s = {}
    for i, j in enumerate(oa):
        s[j] = s.get(j, 0.0) + 1.0 / (off + i)
    for i, j in enumerate(ob):
        s[j] = s.get(j, 0.0) + 1.0 / (off + i)
    return np.array(sorted(s, key=lambda j: -s[j]))


def cross(oa, ob, k=3):
    new = list(oa)
    if ob[0] != oa[0]:
        pos = int(np.where(oa == ob[0])[0][0])
        if pos < k:
            new.remove(ob[0])
            new.insert(0, ob[0])
    return np.array(new)


per = {}
for mid, g in C[C.stratum == 'np'].groupby('mid', sort=False):
    t = cap.truth_in_cap.get(mid)
    if t is None or not bool(t):
        continue
    g = g.reset_index(drop=True)
    y = g.is_truth.values.astype(int)
    if y.sum() == 0:
        continue
    per[mid] = (build(g), y)
mids = list(per)
n = len(mids)
print('np molecules', n)

# how often the rail writer changes rank 1 at all
fire_all = sum(1 for m in mids if per[m][0][0][0] != per[m][0][1][0]) / n
print('rail writer changes rank 1 on %.3f of molecules (full application)' % fire_all)

base_r1 = sum(sc(per[m][0][0], per[m][1])[0] for m in mids) / n
rail_r1 = sum(sc(per[m][0][1], per[m][1])[0] for m in mids) / n
print('A_base rank1 %.3f   rail(full) rank1 %.3f' % (base_r1, rail_r1))

rng = np.random.default_rng(7)
print('\n%-5s %7s %9s %9s %9s %9s %9s' % ('f', 'fires', 'writer', 'rrf3', 'cross', 'gain_rrf', 'gain_cross'))
for f in (0.02, 0.05, 0.10, 0.25):
    acc = np.zeros(5)
    reps = 40
    for rep in range(reps):
        sel = set(rng.choice(mids, size=max(1, int(round(f * n))), replace=False))
        w_r1 = rr_r1 = cx_r1 = 0
        for m in mids:
            (A, rail), y = per[m]
            B = rail if m in sel else A
            w_r1 += sc(B, y)[0]
            rr_r1 += sc(rrf(A, B), y)[0]
            cx_r1 += sc(cross(A, B), y)[0]
        acc += [len(sel) / n, w_r1 / n, rr_r1 / n, cx_r1 / n, 0]
    acc /= reps
    print('%-5.2f %7.3f %9.3f %9.3f %9.3f %+9.4f %+9.4f' % (
        f, acc[0], acc[1], acc[2], acc[3], acc[2] - acc[1], acc[3] - acc[1]))
