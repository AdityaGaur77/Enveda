"""Validate that the rebuilt first-stage order reproduces hardbench truth_win_rank (1 view)."""
import numpy as np
import pandas as pd

ROOT = r'C:/Users/adity/Downloads/Enveda'
W = f'{ROOT}/analysis/deepseek/work/tta'
C = pd.read_parquet(f'{W}/cands.parquet')
M = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_mols.parquet')
M = M[M.stratum == 'np'].set_index('mid')


def ranks(df, col, mu=0.15):
    out = {}
    for mid, g in df.groupby('mid', sort=False):
        s = g[col].values.astype(np.float64)
        z = (s - s.mean()) / (s.std() + 1e-9)
        eng = z + mu * g['pop'].values
        order = np.argsort(-eng, kind='stable')
        ti = int(np.where(g['is_truth'].values == 1)[0][0])
        out[mid] = int(np.where(order == ti)[0][0]) + 1
    return out


r = ranks(C, 's_base')
d = []
for mid, rk in r.items():
    d.append((mid, rk, int(M.loc[mid, 'truth_win_rank']), int(M.loc[mid, 'n_window']),
              int((C.mid == mid).sum())))
D = pd.DataFrame(d, columns=['mid', 'repro_rank', 'bench_rank', 'n_window', 'n_rebuild'])
print('molecules', len(D))
print('exact rank matches', float((D.repro_rank == D.bench_rank).mean()),
      int((D.repro_rank == D.bench_rank).sum()))
print('window size matches', float((D.n_window == D.n_rebuild).mean()))
if (D.repro_rank != D.bench_rank).any():
    print(D[D.repro_rank != D.bench_rank].head(20).to_string())
print('missing from rebuild', sorted(set(M.index) - set(D.mid))[:10])
