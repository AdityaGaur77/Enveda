import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import GroupKFold

b = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\bench_hard.parquet')
rk = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\baseline_ranks.parquet')
cap = set(rk[rk.truth_in_cap == True].mid)
DROP = {'mid','pid','is_truth','key','smiles','formula','stratum'}
SCORES = {'rr8','nn','nn_pop','eng','pop','frag_def','frag_base','nn_ctrl','nn_ens'}
IDENT = {'src','nn_cos','nn_ctrl_cos','nn_ctrl_fp','nn_fp','nn','nn_ctrl','eng','rr8','pop','frag_def','frag_base'}
ALL = [c for c in b.columns if c not in DROP and c not in SCORES and 'DIAG' not in c.upper()
       and b[c].dtype.kind in 'fib']
SETS = {
    'raw_only(no id channels)': [c for c in ALL if c not in IDENT],
    'raw+src': [c for c in ALL if c not in (IDENT - {'src'})],
    'everything incl nn_cos': ALL,
    'rr8 only': ['rr8'],
}


def evaluate(frame, col, capset):
    d = frame.dropna(subset=[col])
    d = d[d.mid.isin(capset)]
    out = []
    for mid, g in d.groupby('mid', sort=False):
        o = g.sort_values(col, ascending=False)
        i = np.flatnonzero(o.is_truth.values == 1)
        out.append(1.0 / (i[0] + 1) if len(i) and i[0] < 25 else 0.0)
    out = np.array(out)
    return 'n=%d top1=%.3f top5=%.3f mrr=%.3f' % (len(out), (out == 1).mean(), (out >= 0.2).mean(), out.mean())


groups = b.mid.values
for name, feats in SETS.items():
    X = b[feats].astype(np.float32).values; y = b.is_truth.values.astype(np.int8)
    oof = np.zeros(len(b))
    for tr, va in GroupKFold(5).split(X, y, groups):
        m = lgb.LGBMRanker(objective='lambdarank', n_estimators=150, learning_rate=0.05, num_leaves=31,
                           min_child_samples=40, verbose=-1, label_gain=[0, 1])
        m.fit(X[tr], y[tr], group=b.iloc[tr].groupby('mid', sort=False).size().values)
        oof[va] = m.predict(X[va])
    b['_p'] = oof
    print('%-26s %s' % (name, evaluate(b, '_p', cap)), flush=True)

# honest slice: only molecules whose truth is NOT in the train library (src != 3 for the truth row)
tr_src = b[b.is_truth == 1].set_index('mid').src.to_dict()
notr = {m for m, s in tr_src.items() if s != 3}
intr = {m for m, s in tr_src.items() if s == 3}
print('\nmolecules whose truth is in the train library: %d | not in it: %d' % (len(intr), len(notr)))
print('  rr8        in-train %s' % evaluate(b, 'rr8', cap & intr))
print('  rr8        not-in   %s' % evaluate(b, 'rr8', cap & notr))
print('  lgbm(all)  in-train %s' % evaluate(b, '_p', cap & intr))
print('  lgbm(all)  not-in   %s' % evaluate(b, '_p', cap & notr))
b['_r'] = b.rr8
print('  lgbm(raw)  not-in   %s' % evaluate(b, '_p', cap & notr))
