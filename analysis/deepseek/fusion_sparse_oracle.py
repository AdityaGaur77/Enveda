"""Sparse oracle ceiling + visible-400 stub audit.

(1) At a realistic writer firing rate f, what is the ORACLE gain of the writer over the base?
    If the writer only fires on f of molecules, the oracle union cannot exceed base + f*precision_of_fires.
(2) Are the six saved 400-row submission CSVs real predictions or stub/placeholder files?
    If stub, they contain NO rank-1 disagreement and cannot be used to estimate fusion gain.

Run: py -3.11 -I -X utf8 analysis/deepseek/fusion_sparse_oracle.py
"""
import sys
import io
import math
import os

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
for mid, g in C[C.stratum == 'np'].groupby('mid', sort=False):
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
    per[mid] = (A, np.array(rail), y)


def r1(order, y):
    p = np.where(y[order] == 1)[0]
    return 1 if len(p) and p[0] == 0 else 0


mids = list(per)
n = len(mids)
base_r1 = sum(r1(per[m][0], per[m][2]) for m in mids) / n
rail_r1 = sum(r1(per[m][1], per[m][2]) for m in mids) / n
# which molecules does the rail writer change rank 1 on, and is it a fix or a break?
changed = [m for m in mids if per[m][0][0] != per[m][1][0]]
fix = [m for m in changed if r1(per[m][1], per[m][2]) == 1 and r1(per[m][0], per[m][2]) == 0]
brk = [m for m in changed if r1(per[m][0], per[m][2]) == 1 and r1(per[m][1], per[m][2]) == 0]
print('np molecules', n)
print('base rank1 %.4f  rail rank1 %.4f  delta %+0.4f' % (base_r1, rail_r1, rail_r1 - base_r1))
print('writer changes rank1 on %d mols (%.3f): %d fixes, %d breaks' % (len(changed), len(changed) / n, len(fix), len(brk)))

print('\n-- oracle ceiling of a sparse writer at firing rate f (np) --')
print('%-6s %7s %10s %10s %10s' % ('f', 'fires', 'base_r1', 'oracle_r1', 'ceiling'))
rng = np.random.default_rng(11)
for f in (0.02, 0.05, 0.10, 0.25, 1.00):
    orc = 0.0
    reps = 60
    for _ in range(reps):
        sel = set(rng.choice(mids, size=max(1, int(round(f * n))), replace=False))
        o = sum(1 for m in mids if r1(per[m][1], per[m][2]) == 1 or (m not in sel and r1(per[m][0], per[m][2]) == 1)) / n
        orc += o
    orc /= reps
    print('%-6.2f %7.3f %10.4f %10.4f %+10.4f' % (f, f, base_r1, orc, orc - base_r1))

# how many of the writer's rank-1 changes are among the base's WRONG molecules?
print('\nof %d writer changes, %d are fixes (base wrong) = precision %.3f of fires'
      % (len(changed), len(fix), len(fix) / max(1, len(changed))))

print('\n== visible-400 saved submission audit ==')
files = {
    'v29_base': r'work\out_base_v29\submission.csv',
    'phys_smoke': r'work\phys_smoke\submission.csv',
    'nn480_v2np': r'work\klogs\casmi26-nn480-v2np\submission.csv',
    'v52_frag10': r'work\sub_casmi26-v52-frag10\submission.csv',
    'v54_check': r'work\sub_casmi26-v54-check\submission.csv',
}
ETH = 'CCO'
for name, p in files.items():
    full = os.path.join(R, p)
    if not os.path.exists(full):
        print(name, 'MISSING')
        continue
    d = pd.read_csv(full, dtype=str, keep_default_na=False)
    eth = sum(1 for s in d.smiles if s.strip() == ETH)
    uniq = d.smiles.nunique()
    print('%-11s rows=%d unique_smiles=%d ethanol_rows=%d (%.1f%%)' % (name, len(d), uniq, eth, 100 * eth / len(d)))
