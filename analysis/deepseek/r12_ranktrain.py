"""Idea 1 feasibility: what is actually in the released ranker training sets?

Files:
  ext/prvsiyan__casmi26-ranker-features/rank_train.npz        (142,762 x 31, Y/M/G)
  ext/megayak__casmi26-simulated-ranker-rows/sim_rank_rows_*.npz (39 / 51 features)

Questions:
  Q1 keys, shapes, dtypes, label balance, group sizes, situation split.
  Q2 can we identify the query groups -> are they competition molecules? (leak risk)
  Q3 what do the 31 columns look like (scale, correlations) -> is a GBDT trainable
     in minutes on a T4/CPU?
  Q4 does megayak's set carry source labels that allow a leak-free split?
"""
import json
import os
import numpy as np

np.set_printoptions(precision=4, suppress=True, linewidth=200)

P1 = r'ext/prvsiyan__casmi26-ranker-features/rank_train.npz'
P2 = r'ext/megayak__casmi26-simulated-ranker-rows/sim_rank_rows_nofp.npz'
P3 = r'ext/megayak__casmi26-simulated-ranker-rows/sim_rank_rows_fppair.npz'


def describe(path):
    print('=' * 100)
    print(path, 'exists=', os.path.isfile(path),
          ('size=%.1f MB' % (os.path.getsize(path) / 1e6)) if os.path.isfile(path) else '')
    if not os.path.isfile(path):
        return
    d = np.load(path, allow_pickle=True)
    print('keys:', list(d.keys()))
    for k in d.keys():
        a = d[k]
        if a.dtype.kind in 'US' or a.dtype == object:
            try:
                vals, cnt = np.unique(a, return_counts=True)
                print(f'  {k}: shape={a.shape} dtype={a.dtype} n_unique={len(vals)}')
                if len(vals) <= 12:
                    print('     values:', dict(zip(vals.tolist(), cnt.tolist())))
                else:
                    print('     first 5:', vals[:5].tolist())
            except Exception as e:
                print(f'  {k}: shape={a.shape} dtype={a.dtype} ({e})')
        else:
            print(f'  {k}: shape={a.shape} dtype={a.dtype} min={np.nanmin(a):.4g} max={np.nanmax(a):.4g} '
                  f'mean={np.nanmean(a):.4g} nan={int(np.isnan(a).sum()) if a.dtype.kind == "f" else 0}')


describe(P1)
describe(P2)
describe(P3)

print()
print('=' * 100)
print('=== rank_train.npz deep dive ===')
d = np.load(P1, allow_pickle=True)
X, Y, M, G = d['X'], d['Y'], d['M'], d['G']
print('X', X.shape, X.dtype, 'Y', Y.shape, Y.dtype, 'M', M.shape, 'G', G.shape)
print('label balance: Y=1 %d (%.3f%%), Y=0 %d' % ((Y == 1).sum(), 100 * (Y == 1).mean(), (Y == 0).sum()))
ug, cg = np.unique(G, return_counts=True)
print('groups: %d ; rows/group min=%d median=%d max=%d' % (len(ug), cg.min(), int(np.median(cg)), cg.max()))
print('M (situation) counts:', dict(zip(*[a.tolist() for a in np.unique(M, return_counts=True)])))
# positives per group
import collections
pos_per_g = collections.Counter()
for g, y in zip(G, Y):
    if y == 1:
        pos_per_g[g] += 1
ng_with_pos = len(pos_per_g)
print('groups containing a positive: %d / %d' % (ng_with_pos, len(ug)))
# group -> situation
sit = collections.defaultdict(set)
for g, m in zip(G, M):
    sit[g].add(int(m))
multi = sum(1 for v in sit.values() if len(v) > 1)
print('groups with >1 situation: %d' % multi)
print()
print('per-column stats (31 features):')
for j in range(X.shape[1]):
    c = X[:, j]
    nuniq = len(np.unique(c)) if c.dtype.kind in 'iu' else '-'
    print(f'  f{j:02d}: min={c.min():.4g} max={c.max():.4g} mean={c.mean():.4g} std={c.std():.4g} '
          f'nuniq={nuniq} nuniqpos={len(np.unique(c[c>0])) if c.dtype.kind == "f" else "-"}')
print()
print('=== quick GBDT feasibility (sklearn HistGradientBoosting, group-wise split) ===')
try:
    from sklearn.ensemble import HistGradientBoostingClassifier
    import time
    rng = np.random.default_rng(0)
    ugs = np.unique(G)
    rng.shuffle(ugs)
    fit_g = set(ugs[: int(0.7 * len(ugs))].tolist())
    tr = np.array([g in fit_g for g in G])
    te = ~tr
    t0 = time.time()
    clf = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.1, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=0)
    clf.fit(X[tr], Y[tr])
    p = clf.predict_proba(X[te])[:, 1]
    y = Y[te]
    # group-wise ranking accuracy: positive ranked first within its group
    order = np.argsort(-p)
    gte = G[te][order]
    yte = y[order]
    first_pos = {}
    for gg, yy, pp in zip(gte, yte, p):
        if gg not in first_pos:
            first_pos[gg] = (yy, pp)
    top1 = sum(1 for v in first_pos.values() if v[0] == 1)
    from sklearn.metrics import roc_auc_score
    print('fit %.1fs  test rows=%d  AUC=%.4f  groups=%d  top1-hit=%d (%.3f)' % (
        time.time() - t0, te.sum(), roc_auc_score(y, p), len(first_pos), top1, top1 / max(1, len(first_pos))))
    # baseline: random
    print('(a random ranker would hit 1/#candidates of the group; median group size %.0f)' % np.median(cg))
except Exception as e:
    print('sklearn unavailable:', repr(e))
