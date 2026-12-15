"""Honest apples-to-apples: can a learned reranker beat the DEPLOYED fused list, molecule for molecule?

Baseline: the deployed `rr8_fused_ens` rank, evaluated on the 2,842 molecules whose truth is inside the candidate
cap. Challenger: LightGBM lambdarank, 5-fold GroupKFold by molecule, 150 trees, no early stopping on the held-out
fold. Features are every candidate signal the notebook actually computes (the score channels INCLUDED, since the
whole point of a stacker is to recombine them), minus the identity leaks (`src`, the `nn_ctrl_*` control-spectrum
features, which are bench-construction artifacts, not inference-time signals).

Reports the paired win/loss count: +0.02 across 2,842 molecules only means something if it is one-directional.
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold

b = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\bench_hard.parquet')
rk = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\baseline_ranks.parquet')
rk = rk[['mid', 'truth_in_cap', 'rr8_fused_ens', 'rr8_fused', 'n_same_formula']]
b = b.merge(rk, on='mid', how='left')
cap = set(rk[rk.truth_in_cap == True].mid)

LEAK = {'src', 'nn_ctrl_cos', 'nn_ctrl_fp'}
ID = {'mid', 'pid', 'is_truth', 'key', 'smiles', 'formula', 'stratum'}
feats = [c for c in b.columns if c not in ID and c not in LEAK and 'DIAG' not in c.upper()
         and b[c].dtype.kind in 'fib' and not c.startswith('rr8_fused')]
print('features:', len(feats), flush=True)


def rr_of(frame, col, capset):
    out = []
    d = frame[frame.mid.isin(capset)]
    for mid, g in d.groupby('mid', sort=False):
        o = g.sort_values(col, ascending=False, na_position='last')
        pos = np.flatnonzero(o.is_truth.values == 1)
        out.append(1.0 / (pos[0] + 1) if len(pos) and pos[0] < 25 else 0.0)
    a = np.array(out)
    se = float(np.sqrt(a.mean() * (1 - a.mean()) / max(len(a), 1)))
    print('%-24s n=%4d top1=%.4f top5=%.4f mrr=%.4f se=%.4f'
          % (col if len(col) < 24 else col[:24], len(a), (a == 1).mean(), (a >= 0.2).mean(), a.mean(), se),
          flush=True)
    return a


print('\n=== baselines on the same cap set')
base = rr_of(b, 'rr8_fused_ens', cap)
rr_of(b, 'rr8_fused', cap)
rr_of(b, 'rr8', cap)
rr_of(b, 'frag_def', cap)

groups = b.mid.values


def oof(feats_, tag):
    X = b[feats_].astype(np.float32).values
    y = b.is_truth.values.astype(np.int8)
    pred = np.zeros(len(b))
    for tr, va in GroupKFold(5).split(X, y, groups):
        m = lgb.LGBMRanker(objective='lambdarank', n_estimators=150, learning_rate=0.05, num_leaves=31,
                           min_child_samples=40, verbose=-1, label_gain=[0, 1])
        m.fit(X[tr], y[tr], group=b.iloc[tr].groupby('mid', sort=False).size().values)
        pred[va] = m.predict(X[va])
    b['_p'] = pred
    out = rr_of(b, '_p', cap)
    d = out - base
    print('   paired vs deployed: mean %+0.4f | wins %d | losses %d | ties %d'
          % (d.mean(), int((d > 1e-9).sum()), int((d < -1e-9).sum()), int((np.abs(d) <= 1e-9).sum())), flush=True)
    return out, pred


# 1) everything deployable (score channels in)
oof(feats, 'lgbm_all')

# 2) drop the raw spectral cosines too (keep only named discrete features + formula/mass)
no_cos = [c for c in feats if c not in {'nn_cos', 'nn_fp'}]
oof(no_cos, 'lgbm_no_cos')

# 3) only the hand score channels, no engineered features
SCORES = [c for c in ('rr8', 'nn', 'eng', 'pop', 'frag_def', 'frag_base', 'nn_ens', 'nn_pop') if c in b]
oof(SCORES, 'lgbm_scores_only')
