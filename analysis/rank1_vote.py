"""Principle check for rank-1 voting between different pipelines (not the notebook work).

The user's next step is to vote between two different 0.511 public notebooks. This asks the general question on the
hard bench, where we have several engines with independent error modes (neural `nn`, the public Engine2 `eng`, the
forward-fragmentation `frag_def`), all scored on the same candidate sets:

    rule: if engine A and engine B both put the SAME candidate at rank 1, and the deployed leader is a different
          candidate, promote the agreed candidate. Otherwise keep the deployed leader.

Reported: rank-1 accuracy of each engine alone, of the deployed rail (0.549), and of each voting rule, plus the
precision of the fires (how often the agreed challenger is the truth) against the deployed leader's accuracy on the
same molecules. That precision comparison is the whole question: a vote pays only if P(agreed challenger correct)
> P(deployed leader correct | the vote fires).
"""
import io
import itertools
import math
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd

C = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\bench_hard.parquet')
cap = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\baseline_ranks.parquet'
                      ).set_index('mid').truth_in_cap

ENG = [c for c in ('nn', 'eng', 'frag_def', 'rr8', 'frag_base') if c in C.columns]
print('engines:', ENG)


def z(v):
    v = np.asarray(v, float)
    s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else np.zeros_like(v)


def deployed_order(g):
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


rows = []
for mid, g in C.groupby('mid', sort=False):
    y = g.is_truth.values
    dep = deployed_order(g)
    r = dict(mid=mid, dep1=int(y[dep[0]] == 1))
    top1 = {}
    for e in ENG:
        v = g[e].values.astype(float)
        v = np.nan_to_num(v, nan=-1e30, posinf=1e30, neginf=-1e30)
        j = int(np.argmax(v))
        top1[e] = j
        r['t1_' + e] = int(y[j] == 1)
    for a, b in itertools.combinations(ENG, 2):
        ja, jb = top1[a], top1[b]
        fire = int(ja == jb and ja != dep[0])
        r['%s+%s_fire' % (a, b)] = fire
        r['%s+%s_agree' % (a, b)] = int(ja == jb)
        r['%s+%s_hit' % (a, b)] = int(fire and y[ja] == 1)
        r['%s+%s_depok' % (a, b)] = int(fire and y[dep[0]] == 1)
    # 3-engine majority (all three independent engines)
    tri = [top1[e] for e in ('nn', 'eng', 'frag_def') if e in top1]
    if len(tri) == 3 and tri.count(tri[0]) >= 2:
        j = max(set(tri), key=tri.count)
        r['maj3_fire'] = int(j != dep[0])
        r['maj3_hit'] = int(j != dep[0] and y[j] == 1)
        r['maj3_depok'] = int(j != dep[0] and y[dep[0]] == 1)
    else:
        r['maj3_fire'] = r['maj3_hit'] = r['maj3_depok'] = 0
    rows.append(r)
R = pd.DataFrame(rows).set_index('mid').join(cap)
R = R[R.truth_in_cap == True]
n = len(R)

print('\nn =', n, ' deployed rank-1 accuracy = %.3f' % R.dep1.mean())
print('\n%-6s %6s' % ('engine', 'top1'))
for e in ENG:
    print('%-6s %6.3f' % (e, R['t1_' + e].mean()))

print('\n%-14s %5s %5s %5s %8s %8s %8s %8s' %
      ('vote (pair)', 'fires', 'hit', 'depok', 'loss', 'gain', 'dtop1', 'precision'))
for a, b in itertools.combinations(ENG, 2):
    f = int(R['%s+%s_fire' % (a, b)].sum())
    h = int(R['%s+%s_hit' % (a, b)].sum())
    d = int(R['%s+%s_depok' % (a, b)].sum())
    dtop1 = (h - d) / n
    prec = h / f if f else float('nan')
    dep_acc_fire = d / f if f else float('nan')
    print('%-14s %5d %5d %5d %8d %8d %+8.4f %8.3f  (deployed acc on fires %.3f)'
          % ('%s+%s' % (a, b), f, h, d, d, h, dtop1, prec, dep_acc_fire))

print('\nindependence of each pair (share of molecules where both engines put the SAME candidate first):')
for a, b in itertools.combinations(ENG, 2):
    col = '%s+%s' % (a, b)
    print('  %-14s agreement %.3f   vote fires on %.3f of molecules'
          % (col, R[col + '_agree'].mean(), R[col + '_fire'].mean()))

f = int(R.maj3_fire.sum()); h = int(R.maj3_hit.sum()); d = int(R.maj3_depok.sum())
print('\n3-engine majority: fires %d  hit %d  deployed-right-when-fired %d  dtop1 %+0.4f  precision %.3f'
      % (f, h, d, (h - d) / n, h / f if f else float('nan')))

print('\ncoverage: molecules where the vote never fires: %d (%.1f%%)'
      % (int((R.maj3_fire == 0).sum()), 100.0 * int((R.maj3_fire == 0).sum()) / n))
