"""Full-list rerank through the DEPLOYED rail, using only features the overlay can compute at inference.

The shipped `_RR8_OVERLAY` re-orders ONLY the candidates that share the leader's formula, freezing train-library
structures. Measured through that rail a learned model beats the shipped RR8 by +0.003 MRR (deploy_eval_report.json)
- too little to ship. This asks the other question: if the same model is allowed to re-order the WHOLE list
(`fused = z(-log pos) + alpha*z(score)`, no formula group, no freeze), how much is the rail itself costing us?

Base order is the deployed one: z(nn_ens) + 0.5 z(pop). Model features are exactly the RR8 feature set the overlay
computes from spectra + candidate SMILES (no nn / pop / mass_ppm / tani / formula columns), 5-fold GroupKFold by
molecule, so no molecule is scored by a model that saw it.
"""
import io
import math
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

B = r'C:\Users\adity\Downloads\Enveda\work\hardbench\bench_hard.parquet'
C = pd.read_parquet(B)
M = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\bench_hard_mols.parquet').set_index('mid')

NOT_IN_OVERLAY = {'nn', 'nn_cos', 'nn_fp', 'nn_ctrl', 'nn_ctrl_cos', 'nn_ctrl_fp', 'nn_ens', 'pop', 'eng',
                  'nn_pop', 'ens_pop', 'frag_def', 'frag_base', 'rr8', 'formula_lead', 'formula_share',
                  'mass_ppm', 'tani_leader', 'n_same_formula'}
ID = {'mid', 'pid', 'is_truth', 'key', 'smiles', 'formula', 'stratum', 'src'}
frag_feats = [c for c in C.columns if c not in ID and c not in NOT_IN_OVERLAY and 'DIAG' not in c.upper()
              and C[c].dtype.kind in 'fib']
print('overlay-visible features:', len(frag_feats))


def z(v):
    v = np.asarray(v, float)
    s = v.std()
    return (v - v.mean()) / s if s > 1e-12 else np.zeros_like(v)


def truth_rank(score, y):
    t = score[y == 1][0]
    return 1 + int(np.sum(score > t))


def fused_list(g, base, score, alpha):
    """z(-log pos) + alpha*z(score), over the whole list. Returns a score vector reproducing the order."""
    order = np.argsort(-base, kind='stable')
    pos = np.empty(len(order))
    pos[order] = np.arange(len(order))
    fused = z(-np.log(pos + 1)) + alpha * z(score)
    sc = np.empty(len(order))
    sc[np.argsort(-fused, kind='stable')] = -np.arange(len(order))
    return sc


groups = C.mid.values
X = C[frag_feats].astype(np.float32).values
y = C.is_truth.values.astype(np.int8)
oof = np.zeros(len(C))
for tr, va in GroupKFold(5).split(X, y, groups):
    m = lgb.LGBMRanker(objective='lambdarank', n_estimators=300, learning_rate=0.04, num_leaves=31,
                       min_child_samples=40, subsample=0.8, colsample_bytree=0.8, verbose=-1, label_gain=[0, 1])
    m.fit(X[tr], y[tr], group=C.iloc[tr].groupby('mid', sort=False).size().values)
    oof[va] = m.predict(X[va])
C['_m'] = oof

rows = []
for mid, g in C.groupby('mid', sort=False):
    yt = g.is_truth.values
    nnv, ctl, pop = g.nn.values, g.nn_ctrl.values, g['pop'].values
    ens = 0.5 * z(nnv) + 0.5 * z(ctl)
    base = z(ens) + 0.5 * z(pop)
    r = dict(mid=mid)
    r['deployed'] = truth_rank(fused_list(g, base, g.rr8.values, 1.0), yt)
    for a in (0.5, 1.0, 2.0, 3.0, 5.0):
        r['full_a%s' % a] = truth_rank(fused_list(g, base, g._m.values, a), yt)
    # gate: only promote the model's best candidate over the incumbent top when the margin clears `d`
    order = np.argsort(-base, kind='stable')
    rr = np.argsort(-g.rr8.values, kind='stable')
    ms = g._m.values
    top = order[0]
    best = int(np.argmax(ms))
    for d in (0.0, 0.5, 1.0, 1.5, 2.0):
        sc = base.copy()
        if best != top and z(ms)[best] - z(ms)[top] > d:
            sc[best] = base.max() + 1e-6      # single-slot promotion, nothing else moves
        r['gate_d%s' % d] = truth_rank(sc, yt)
    rows.append(r)
R = pd.DataFrame(rows).set_index('mid').join(M[['stratum', 'truth_src']])
cap = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\baseline_ranks.parquet'
                      ).set_index('mid').truth_in_cap
R = R.join(cap, how='left')
R = R[R.truth_in_cap == True]


def rr(s):
    a = np.where(s <= 25, 1.0 / s, 0.0)
    return a


print('\n%-12s %6s %6s %6s' % ('variant', 'top1', 'top5', 'mrr'))
for c in R.columns:
    if not (c.startswith(('full_', 'gate_')) or c == 'deployed'):
        continue
    a = rr(R[c].values)
    print('%-12s %6.3f %6.3f %6.3f   vs deployed dMRR %+0.4f  wins %d losses %d'
          % (c, (R[c] == 1).mean(), (R[c] <= 5).mean(), a.mean(), a.mean() - rr(R.deployed.values).mean(),
             int((rr(R[c].values) > rr(R.deployed.values)).sum()),
             int((rr(R[c].values) < rr(R.deployed.values)).sum())))

print('\nby stratum, best full-list alpha')
for st in ('np', 'tims'):
    s = R[R.stratum == st]
    print(' ', st, 'n=%d' % len(s))
    for c in ('deployed', 'full_a1.0', 'full_a2.0', 'gate_d0.0', 'gate_d1.0'):
        a = rr(s[c].values)
        print('    %-12s top1=%.3f mrr=%.3f' % (c, (s[c] == 1).mean(), a.mean()))
