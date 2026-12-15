"""Profile the three test-set structures on the R6 non-example isobench bench."""
import pickle, numpy as np, pandas as pd, collections
d = pd.read_parquet('work/isobench/features.parquet')
d = d[~d.mid.str.contains('enveda', case=False)]
z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v) or 1)
L, T, F = {}, {}, {}
for mid, g in d.groupby('mid'):
    if g.truth.sum() != 1 or len(g) < 2:
        continue
    s = np.nan_to_num(z(g.glacier_ft2.values)) + np.nan_to_num(z(g.metfrag.values)) + 0.25 * np.nan_to_num(z(g['pop'].values))
    g = g.iloc[np.argsort(-s, kind='stable')]
    L[mid] = list(g.smiles)[:25]
    T[mid] = int(np.argmax(g.truth.values)) + 1
    F[mid] = g.iloc[np.argmax(g.truth.values)].smiles
print('lists', len(L), 'r1', sum(v == 1 for v in T.values()), 'r2', sum(v == 2 for v in T.values()), 'rank>2', sum(v > 2 for v in T.values()))
# truth rank distribution
print(pd.Series(list(T.values())).value_counts().sort_index().head(10).to_string())
# same compound across libraries: k14 = mid.split(':')[1]
byk = collections.defaultdict(list)
for m in L:
    byk[m.split(':')[1]].append(m)
dups = {k: v for k, v in byk.items() if len(v) > 1}
print('k14 total', len(byk), 'duplicate-compound groups', len(dups), 'mids in groups', sum(len(v) for v in dups.values()))
print('group size dist', collections.Counter(len(v) for v in dups.values()))
print('dup group lib mixes', collections.Counter(tuple(sorted(m.split(':')[0] for m in v)) for v in dups.values()).most_common(8))
# For duplicate groups: do their lists share the same truth SMILES? (same compound -> same truth)
sameTruth = 0; diffTruth = 0
for k, ms in dups.items():
    ts = {F[m] for m in ms}
    if len(ts) == 1: sameTruth += 1
    else: diffTruth += 1
print('dup groups same truth smiles', sameTruth, 'diff', diffTruth)
# truth rank agreement within dup groups
for k, ms in list(dups.items())[:10]:
    print(k, [(m, T[m]) for m in ms], [F[m][:30] for m in ms])
