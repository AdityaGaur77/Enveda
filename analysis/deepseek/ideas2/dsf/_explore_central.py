import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd, numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs

frames = []
for k in range(3):
    d = pd.read_parquet(f'work/out_v69-fair{k}/rank_rows.parquet')
    d['shard'] = k
    frames.append(d)
df = pd.concat(frames, ignore_index=True)

df = df[df.sub_rank <= 25].copy()
fps = {}
for s in df.smiles.unique():
    m = Chem.MolFromSmiles(s)
    fps[s] = AllChem.GetMorganFingerprintAsBitVect(m, 2, nBits=2048) if m is not None else None

rows = []
for mid, g in df.groupby('mid'):
    g = g.sort_values('sub_rank')
    smis = g.smiles.tolist()
    fps_g = [fps[s] for s in smis]
    n = len(smis)
    # pairwise tanimoto
    T = np.zeros((n, n))
    for i in range(n):
        if fps_g[i] is None: continue
        sims = DataStructs.BulkTanimotoSimilarity(fps_g[i], [f for f in fps_g if f is not None])
        # careful: skipping None changes index; assume all parse
        T[i, :] = sims
    np.fill_diagonal(T, np.nan)
    for i, r in enumerate(g.itertuples()):
        others = np.delete(T[i], i)
        others = others[~np.isnan(others)]
        rows.append(dict(mid=mid, sub_rank=int(r.sub_rank), is_truth=int(r.is_truth),
                         central=float(np.nanmean(others)) if len(others) else np.nan,
                         maxsim=float(np.nanmax(others)) if len(others) else np.nan,
                         mean_top3=float(np.nanmean(np.sort(others)[-3:])) if len(others)>=3 else np.nan,
                         nsib=len(others), formula=r.formula))
c = pd.DataFrame(rows)
print(c.groupby('is_truth')[['central','maxsim','mean_top3']].mean().to_string())

# pairs: truth at 2-25 vs rank1
pairs = []
for mid, g in c.groupby('mid'):
    t = g[g.is_truth == 1]
    r1 = g[g.sub_rank == 1]
    r2 = g[g.sub_rank == 2]
    if len(t) != 1 or len(r1) != 1: continue
    pairs.append(dict(mid=mid, truth_rank=int(t.sub_rank.iloc[0]),
                      ct=float(t.central.iloc[0]), c1=float(r1.central.iloc[0]),
                      mt=float(t.maxsim.iloc[0]), m1=float(r1.maxsim.iloc[0]),
                      c2=float(r2.central.iloc[0]) if len(r2) else np.nan,
                      mt3=float(t.mean_top3.iloc[0]), m13=float(r1.mean_top3.iloc[0])))
P = pd.DataFrame(pairs)
err = P[(P.truth_rank >= 2) & (P.truth_rank <= 25)]
ok = P[P.truth_rank == 1]
print('\nERROR pairs n', len(err))
print('truth less central:', (err.ct < err.c1).mean(), 'more central:', (err.ct > err.c1).mean())
print('truth lower maxsim:', (err.mt < err.m1).mean(), 'higher:', (err.mt > err.m1).mean())
print('truth lower top3:', (err.mt3 < err.m13).mean(), 'higher:', (err.mt3 > err.m13).mean())
print('mean ct/c1', err.ct.mean().round(3), err.c1.mean().round(3), ' delta', (err.ct-err.c1).mean().round(3))
print('\nBASE RATE truth@1 n', len(ok))
print('r2 less central than truth:', (ok.c2 < ok.ct).mean(), 'r2 more central:', (ok.c2 > ok.ct).mean())
print('mean ct/c2', ok.ct.mean().round(3), ok.c2.mean().round(3), ' delta', (ok.c2-ok.ct).mean().round(3))
