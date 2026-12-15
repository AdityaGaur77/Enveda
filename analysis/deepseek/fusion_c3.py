"""C3: does adding a genuinely different engine (MetFrag-lite `frag_def`) to the deployed rail pay?

Base line = the shipped RR8 group rail (B1) on z(nn_ens)+0.5 z(pop). Second list = the frag_def order.
Rules: RRF at weights 0.3/0.6/1.0, full list and rank-1-only. Bootstrap CI over molecules.

Leak-free judge: hardbench, sanpier `split == validation` molecules, truth_in_cap.

Run: py -3.11 -I -X utf8 analysis/deepseek/fusion_c3.py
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


per = {}
for mid, g in C.groupby('mid', sort=False):
    t = cap.truth_in_cap.get(mid)
    if t is None or not bool(t):
        continue
    g = g.reset_index(drop=True)
    y = g.is_truth.values.astype(int)
    if y.sum() == 0:
        continue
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
    frag = np.argsort(-np.nan_to_num(g.frag_def.values.astype(float), nan=-1e30), kind='stable')
    per[mid] = dict(y=y, base=np.array(rail), frag=frag, stratum=g.stratum.iloc[0])


def rrf(oa, ob, w, off=3.0):
    s = {}
    for i, j in enumerate(oa):
        s[j] = s.get(j, 0.0) + 1.0 / (off + i)
    for i, j in enumerate(ob):
        s[j] = s.get(j, 0.0) + w / (off + i)
    return np.array(sorted(s, key=lambda j: -s[j]))


def rr1(order, y):
    p = np.where(y[order] == 1)[0]
    return (1 if len(p) and p[0] == 0 else 0), (1.0 / (p[0] + 1) if len(p) and p[0] < 25 else 0.0)


def run(mids, w, rank1_only=False):
    d1 = []
    dm = []
    for m in mids:
        P = per[m]
        y = P['y']
        b1, bm = rr1(P['base'], y)
        if rank1_only:
            f = rrf(P['base'], P['frag'], w)
            order = P['base'] if f[0] == P['base'][0] else np.concatenate([[f[0]], [i for i in P['base'] if i != f[0]]])
        else:
            order = rrf(P['base'], P['frag'], w)
        f1, fm = rr1(order, y)
        d1.append(f1 - b1)
        dm.append(fm - bm)
    return np.array(d1, float), np.array(dm, float)


mids = list(per)
rng = np.random.default_rng(0)
B = 2000
print('%-6s %-10s %5s %8s %8s %8s %8s' % ('stratum', 'rule', 'n', 'd_r1', 'CI_lo', 'CI_hi', 'd_mrr'))
for stratum in ['np', 'tims', 'pooled']:
    ms = mids if stratum == 'pooled' else [m for m in mids if per[m]['stratum'] == stratum]
    for w in (0.3, 0.6, 1.0):
        for r1only in (False, True):
            d1, dm = run(ms, w, r1only)
            idx = rng.integers(0, len(ms), size=(B, len(ms)))
            boot = d1[idx].mean(1)
            tag = ('rrf%.1f' % w) + ('_r1only' if r1only else '')
            print('%-6s %-10s %5d %+8.4f %8.4f %8.4f %+8.4f' % (
                stratum, tag, len(ms), d1.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), dm.mean()))

print('\npublic-score equivalent: d_r1 * 125 molecules * 0.004  (125 public molecules, 1 rank-1 fix = +0.004)')
