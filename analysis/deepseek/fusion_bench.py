"""Fusion test on the hard isomer bench (leak-free: sanpier validation split).

Question: two public 0.511 lines share ONE frozen 59-cell bundle (see _frozen.py), so they differ
only in their visible post-pipeline cells, i.e. in which rank-1 writer fires. Does fusing two such
lines beat the better single line?

We cannot run two Kaggle notebooks here, but we can build the same situation on the bench: a common
candidate list and a common base order, plus different rank-1 writers on top of it.

  A  = z(nn_ens) + 0.5 z(pop)                      the pipeline-like base order
  B1 = A + RR8 group rail (deployed rule)          a rank-1 writer that swaps inside the leader formula
  B2 = A + a promotion gate on frag_def            an ExtLib/VT-like "promote a challenger" writer
  B3 = frag_def order                              a genuinely DIFFERENT engine (optimistic upper bound)
  B4 = eng order                                   another different engine

Rules compared against the better single line: RRF(3), RRF weighted, cross-rank promotion, oracle.

Run: py -3.11 -I -X utf8 analysis/deepseek/fusion_bench.py
"""
import sys
import io
import math
import itertools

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
    """Return dict name -> order (array of row indices, best first)."""
    n = len(g)
    nn, ctrl = g.nn.values.astype(float), g.nn_ctrl.values.astype(float)
    nn = np.nan_to_num(nn, nan=-1e30)
    ctrl = np.nan_to_num(ctrl, nan=-1e30)
    ens = 0.5 * z(nn) + 0.5 * z(ctrl)
    pop = np.nan_to_num(g['pop'].values.astype(float), nan=0.0)
    base_score = z(ens) + 0.5 * z(pop)
    A = np.argsort(-base_score, kind='stable')
    out = {'A_base': A}

    # B1: deployed RR8 rail - re-order the leader-formula group only
    form = g.formula.values
    lead = form[A[0]]
    grp = np.array([i for i in A if form[i] == lead], int)
    new = list(A)
    if len(grp) >= 2:
        pos = np.empty(n, int)
        pos[A] = np.arange(n)
        slots = sorted(pos[i] for i in grp)
        fused = z([-math.log(pos[i] + 1) for i in grp]) + z(g.rr8.values[grp])
        for s, i in zip(slots, [grp[j] for j in np.argsort(-fused, kind='stable')]):
            new[s] = i
    out['B1_rr8rail'] = np.array(new)

    # B2: ExtLib/VT-like promotion gate: promote the best frag_def challenger in ranks 2..5 when it
    # beats the leader's frag_def by a margin (the shape of a direct-hit promotion).
    fd = np.nan_to_num(g.frag_def.values.astype(float), nan=-1e30)
    new2 = list(A)
    if n >= 2:
        chal = [i for i in A[1:5]]
        if chal:
            j = max(chal, key=lambda i: fd[i])
            if fd[j] > fd[A[0]] + 0.05:
                new2.remove(j)
                new2.insert(0, j)
    out['B2_gate'] = np.array(new2)

    # B3/B4: genuinely different engines
    out['B3_frag'] = np.argsort(-np.nan_to_num(g.frag_def.values.astype(float), nan=-1e30), kind='stable')
    out['B4_eng'] = np.argsort(-np.nan_to_num(g.eng.values.astype(float), nan=-1e30), kind='stable')
    return out


def score(order, y):
    """(rank1, rr@25)."""
    pos = np.where(y[order] == 1)[0]
    if len(pos) == 0:
        return 0, 0.0
    r = int(pos[0]) + 1
    return (1 if r == 1 else 0), (1.0 / r if r <= 25 else 0.0)


def rrf(oa, ob, wa=1.0, wb=1.0, off=3.0):
    sc = {}
    for i, j in enumerate(oa):
        sc[j] = sc.get(j, 0.0) + wa / (off + i)
    for i, j in enumerate(ob):
        sc[j] = sc.get(j, 0.0) + wb / (off + i)
    return np.array(sorted(sc, key=lambda j: -sc[j]))


def cross_promote(oa, ob, k=3):
    """Keep A's leader unless B's leader sits in A's top-k and B ranks it first."""
    new = list(oa)
    if ob[0] != oa[0]:
        pos = int(np.where(oa == ob[0])[0][0])
        if pos < k:
            new.remove(ob[0])
            new.insert(0, ob[0])
    return np.array(new)


rows = []
pairs = list(itertools.combinations(['A_base', 'B1_rr8rail', 'B2_gate', 'B3_frag', 'B4_eng'], 2))
for stratum, Cg in C.groupby('stratum'):
    print('\n' + '=' * 100)
    print('stratum', stratum)
    per = {}
    for mid, g in Cg.groupby('mid', sort=False):
        tic = cap.truth_in_cap.get(mid)
        if tic is None or not bool(tic):
            continue
        g = g.reset_index(drop=True)
        y = g.is_truth.values.astype(int)
        if y.sum() == 0:
            continue
        per[mid] = (build(g), y)
    n = len(per)
    print('molecules', n)

    def ev(name):
        r1 = mrr = 0.0
        for mid, (orders, y) in per.items():
            a, b = score(orders[name], y)
            r1 += a
            mrr += b
        return r1, mrr / n

    print('\n-- single lines --')
    print('%-12s %7s %7s' % ('line', 'rank1', 'MRR25'))
    singles = {}
    for name in ['A_base', 'B1_rr8rail', 'B2_gate', 'B3_frag', 'B4_eng']:
        r1, mr = ev(name)
        singles[name] = (r1, mr)
        print('%-12s %7.3f %7.4f' % (name, r1 / n, mr))

    print('\n-- pairs: disagreement and what fusion buys over the better single --')
    hdr = '%-12s %-12s %5s %6s %8s %8s %8s %8s %8s' % (
        'A', 'B', 'agr', 'oracle', 'best_sing', 'rrf3', 'rrf.6', 'cross', 'oracle_d')
    print(hdr)
    for a, b in pairs:
        agree = sum(1 for mid, (o, y) in per.items() if o[a][0] == o[b][0]) / n
        best_single = max(singles[a][0], singles[b][0]) / n
        best_mrr = max(singles[a][1], singles[b][1])
        orc = sum(1 for mid, (o, y) in per.items() if y[o[a][0]] == 1 or y[o[b][0]] == 1) / n
        r1_rrf = r1_w = r1_x = 0
        for mid, (o, y) in per.items():
            r1_rrf += score(rrf(o[a], o[b]), y)[0]
            r1_w += score(rrf(o[a], o[b], 1.0, 0.6), y)[0]
            r1_x += score(cross_promote(o[a], o[b]), y)[0]
        print('%-12s %-12s %5.3f %6.3f %8.3f %8.3f %8.3f %8.3f %+8.4f' % (
            a, b, agree, orc, best_single, r1_rrf / n, r1_w / n, r1_x / n, orc - best_single))

    print('\n-- 3-line sets: oracle ceiling over the best single --')
    best = None
    for trio in itertools.combinations(['A_base', 'B1_rr8rail', 'B2_gate', 'B3_frag', 'B4_eng'], 3):
        orc = sum(1 for mid, (o, y) in per.items() if any(y[o[t][0]] == 1 for t in trio)) / n
        bs = max(singles[t][0] for t in trio) / n
        r1_rrf = sum(1 for mid, (o, y) in per.items()
                     if score(rrf(rrf(o[trio[0]], o[trio[1]]), o[trio[2]]), y)[0]) / n
        print('%-38s oracle %.3f  best_single %.3f  ceiling %+0.4f  rrf3 %.3f' %
              ('+'.join(trio), orc, bs, orc - bs, r1_rrf))
        if best is None or orc - bs > best[1]:
            best = ('+'.join(trio), orc - bs, r1_rrf)
    print('\nbest trio by ceiling:', best)
