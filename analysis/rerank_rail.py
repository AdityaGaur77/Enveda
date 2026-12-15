"""How much is the shipped RR8 rail's formula-group restriction costing?

Shipped rail (`_RR8_OVERLAY`): re-order ONLY the candidates sharing the leader's formula, inside their own slots.
This measures four rails with the SAME rr8 score and the SAME base order (z(nn_ens) + 0.5 z(pop)):

  group   : reorder only the leader-formula members, inside their slots      <- shipped
  full    : reorder every candidate by z(-log pos) + alpha*z(rr8)            <- one-line change

plus the same two rails driven by a learned model score instead of rr8 (the model sees only overlay-visible
features: spectra + candidate SMILES). 5-fold GroupKFold by molecule.

Caveat that matters for reading the numbers: every bench truth is a TRAIN structure, so the shipped overlay's
FREEZE branch (train structures keep their slots) would pin every truth here and cannot be evaluated on this bench.
All variants below are freeze-free, i.e. they measure the reorder window, not the freeze policy.
"""
import io
import math
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

C = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\bench_hard.parquet')
M = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\bench_hard_mols.parquet').set_index('mid')
cap = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\baseline_ranks.parquet'
                      ).set_index('mid').truth_in_cap


def z(v):
    v = np.asarray(v, float)
    s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else np.zeros_like(v)


def truth_rank(score, y):
    return 1 + int(np.sum(score > score[y == 1][0]))


def rail(g, base, score, alpha, full):
    order = np.argsort(-base, kind='stable')
    n = len(order)
    form = g.formula.values
    lead_f = form[order[0]]
    grp = order if full else np.array([i for i in order if form[i] == lead_f])
    new = list(order)
    if len(grp) >= 2:
        pos = np.empty(n, int)
        pos[order] = np.arange(n)
        slots = sorted(pos[i] for i in grp)
        fused = z([-math.log(pos[i] + 1) for i in grp]) + alpha * z(score[grp])
        reo = [grp[j] for j in np.argsort(-fused, kind='stable')]
        for s, i in zip(slots, reo):
            new[s] = i
    sc = np.empty(n)
    sc[np.array(new)] = -np.arange(n)
    return sc


NOT_IN_OVERLAY = {'nn', 'nn_cos', 'nn_fp', 'nn_ctrl', 'nn_ctrl_cos', 'nn_ctrl_fp', 'nn_ens', 'pop', 'eng',
                  'nn_pop', 'ens_pop', 'frag_def', 'frag_base', 'rr8', 'formula_lead', 'formula_share',
                  'mass_ppm', 'tani_leader'}
ID = {'mid', 'pid', 'is_truth', 'key', 'smiles', 'formula', 'stratum', 'src'}
frag = [c for c in C.columns if c not in ID and c not in NOT_IN_OVERLAY and 'DIAG' not in c.upper()
        and C[c].dtype.kind in 'fib']

X = C[frag].astype(np.float32).values
y = C.is_truth.values.astype(np.int8)
oof = np.zeros(len(C))
for tr, va in GroupKFold(5).split(X, y, C.mid.values):
    m = lgb.LGBMRanker(objective='lambdarank', n_estimators=300, learning_rate=0.04, num_leaves=31,
                       min_child_samples=40, subsample=0.8, colsample_bytree=0.8, verbose=-1, label_gain=[0, 1])
    m.fit(X[tr], y[tr], group=C.iloc[tr].groupby('mid', sort=False).size().values)
    oof[va] = m.predict(X[va])
C['_m'] = oof

VARIANTS = [('group rr8 a1 (shipped)', 'rr8', 1.0, False),
            ('group model a1', 'm', 1.0, False),
            ('full rr8 a0.5', 'rr8', 0.5, True),
            ('full rr8 a1', 'rr8', 1.0, True),
            ('full rr8 a1.5', 'rr8', 1.5, True),
            ('full rr8 a2', 'rr8', 2.0, True),
            ('full model a1', 'm', 1.0, True),
            ('full model a2', 'm', 2.0, True),
            ('full model a5', 'm', 5.0, True)]
rows = []
for mid, g in C.groupby('mid', sort=False):
    yt = g.is_truth.values
    ens = 0.5 * z(g.nn.values) + 0.5 * z(g.nn_ctrl.values)
    base = z(ens) + 0.5 * z(g['pop'].values)
    r = dict(mid=mid)
    for name, src, a, full in VARIANTS:
        r[name] = truth_rank(rail(g, base, g.rr8.values if src == 'rr8' else g._m.values, a, full), yt)
    rows.append(r)
R = pd.DataFrame(rows).set_index('mid').join(M[['stratum']]).join(cap)


def rep(tag, s):
    a = np.where(s <= 25, 1.0 / s, 0.0)
    return tag, float((s == 1).mean()), float((s <= 5).mean()), float(a.mean())


R = R[R.truth_in_cap == True]
print('n =', len(R))
print('%-24s %6s %6s %6s' % ('rail', 'top1', 'top5', 'mrr'))
base_arr = R[VARIANTS[0][0]].values
for name, *_ in VARIANTS:
    t, t1, t5, mr = rep(name, R[name].values)
    aa = np.where(R[name].values <= 25, 1.0 / R[name].values, 0)
    bb = np.where(base_arr <= 25, 1.0 / base_arr, 0)
    print('%-24s %6.3f %6.3f %6.3f   dMRR %+0.4f  wins %d losses %d'
          % (t, t1, t5, mr, aa.mean() - bb.mean(), int((aa > bb).sum()), int((aa < bb).sum())))

print('\nby stratum')
for st in ('np', 'tims'):
    s = R[R.stratum == st]
    print('  %s n=%d' % (st, len(s)))
    for name in ('group rr8 a1 (shipped)', 'full rr8 a1', 'full rr8 a2', 'full model a2'):
        t, t1, t5, mr = rep(name, s[name].values)
        print('    %-24s top1 %.3f mrr %.3f' % (t, t1, mr))
