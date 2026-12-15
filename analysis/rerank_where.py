"""Is the reranker gain real, transferable, and where does it come from?

Three questions, all on the same 2,842 cap molecules:
  1. Is any feature label-derived (a leak)?  print the exact feature list.
  2. Which channels carry the gain?  drop library-similarity channels (nn/nn_cos/eng/pop) -> does it still beat
     the deployed fused list?  That subset is the only one whose distribution is similar on Enveda test molecules,
     which have no sibling spectra in the train library.
  3. Does it actually promote ranks 2-5 to 1?  That is the only headroom left (measured on the LB: ranks 2-5 are
     worth +0.037 in total, everything past rank 5 is worth 0.001).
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
rk = rk[['mid', 'truth_in_cap', 'rr8_fused_ens', 'n_same_formula']]
truth_src = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\bench_hard_mols.parquet'
                            ).set_index('mid')['truth_src'].to_dict()
b = b.merge(rk, on='mid', how='left')
cap = set(rk[rk.truth_in_cap == True].mid)

LEAK = {'src', 'nn_ctrl_cos', 'nn_ctrl_fp', 'truth_in_cap'}
ID = {'mid', 'pid', 'is_truth', 'key', 'smiles', 'formula', 'stratum'}
feats = [c for c in b.columns if c not in ID and c not in LEAK and 'DIAG' not in c.upper()
         and b[c].dtype.kind in 'fib' and not c.startswith('rr8_fused')]
print('all features (%d):' % len(feats))
print('  ' + ', '.join(feats))

LIB = {'nn', 'nn_cos', 'nn_fp', 'nn_ctrl', 'nn_ens', 'eng', 'pop', 'nn_pop', 'ens_pop', 'rr8', 'frag_def',
       'nn_pop'}
intrinsic = [c for c in feats if c not in LIB]
print('\nintrinsic features (%d):' % len(intrinsic))
print('  ' + ', '.join(intrinsic))


def ranks_of(col, capset):
    out, mids = [], []
    d = b[b.mid.isin(capset)]
    for mid, g in d.groupby('mid', sort=False):
        o = g.sort_values(col, ascending=False, na_position='last')
        p = np.flatnonzero(o.is_truth.values == 1)
        out.append(1.0 / (p[0] + 1) if len(p) and p[0] < 25 else 0.0)
        mids.append(mid)
    return np.array(out), np.array(mids)


def rep(tag, arr, capset):
    m = np.isin(np.array([m for m in b[b.mid.isin(capset)].mid.drop_duplicates()]), np.array([]))
    print('%-20s n=%4d top1=%.4f top5=%.4f mrr=%.4f'
          % (tag, len(arr), (arr == 1).mean(), (arr >= 0.2).mean(), arr.mean()), flush=True)


base, mids = ranks_of('rr8_fused_ens', cap)
rep('deployed fused', base, cap)
base_rank = np.where(base > 0, 1.0 / np.maximum(base, 1e-9), 99.0)   # 1/rank
dep_rank = np.where(base > 0, np.round(1.0 / np.maximum(base, 1e-9)), 99)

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
    arr, _ = ranks_of('_p', cap)
    rep(tag, arr, cap)
    return arr


print('\n=== challengers (5-fold GroupKFold by molecule, 150 trees, no early stopping)')
a_all = oof(feats, 'lgbm_all')
a_int = oof(intrinsic, 'lgbm_intrinsic')

print('\n=== promotion of deployed ranks 2-5 (the only headroom)')
for tag, arr in (('lgbm_all', a_all), ('lgbm_intrinsic', a_int)):
    sel = (dep_rank >= 2) & (dep_rank <= 5)
    print('  deployed rank 2-5: %d molecules | %s promotes to 1: %.3f | demotes past 25: %.3f'
          % (sel.sum(), tag, (arr[sel] == 1).mean(), (arr[sel] == 0).mean()))
sel = dep_rank == 1
for tag, arr in (('lgbm_all', a_all), ('lgbm_intrinsic', a_int)):
    print('  deployed rank 1: %d molecules | %s keeps at 1: %.3f' % (sel.sum(), tag, (arr[sel] == 1).mean()))

print('\n=== by stratum')
str_of = b.loc[b.is_truth == 1].set_index('mid').stratum.to_dict()
for st in sorted(set(str_of.values())):
    keep = {m for m in cap if str_of.get(m) == st}
    i = np.isin(mids, list(keep))
    print('  %s n=%d' % (st, i.sum()))
    for tag, arr in (('deployed', base), ('lgbm_all', a_all), ('lgbm_intrinsic', a_int)):
        x = arr[i]
        print('     %-16s top1=%.4f mrr=%.4f' % (tag, (x == 1).mean(), x.mean()))

print('\n=== by truth source (1 = tims library, 3 = np pool)')
for s in sorted(set(truth_src.values())):
    keep = {m for m in cap if truth_src.get(m) == s}
    i = np.isin(mids, list(keep))
    if i.sum() < 30:
        continue
    print('  truth_src=%s n=%d' % (s, i.sum()))
    for tag, arr in (('deployed', base), ('lgbm_all', a_all), ('lgbm_intrinsic', a_int)):
        x = arr[i]
        print('     %-16s top1=%.4f mrr=%.4f' % (tag, (x == 1).mean(), x.mean()))
