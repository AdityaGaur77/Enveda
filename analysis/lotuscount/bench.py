"""Does 'how widely is this structure reported in LOTUS' (genera / species / references) re-rank the bench lists?
Bench = work/siteloc/baseline.parquet (top-25 by A, np + tims strata) joined to work/hardbench/bench_hard.parquet (key, pop).
Fusion z(A) + w * z(log1p count) with paired bootstrap. python -X utf8 analysis/lotuscount/bench.py"""
import numpy as np, pandas as pd
R = 'C:/Users/adity/Downloads/Enveda'
L = pd.read_parquet(f'{R}/work/lotuscount/lotus_structure_genus.parquet')
C = L.groupby('ik14').agg(n_genus=('genus', 'nunique'), n_species=('n_species', 'sum'), n_refs=('n_references', 'sum'))
B = pd.read_parquet(f'{R}/work/siteloc/baseline.parquet')
H = pd.read_parquet(f'{R}/work/hardbench/bench_hard.parquet', columns=['mid', 'pid', 'key', 'pop'])
B = B.merge(H, on=['mid', 'pid'], how='left')
B['k14'] = B.key.astype(str).str[:14]
B = B.join(C, on='k14')
for c in ('n_genus', 'n_species', 'n_refs'):
    B[c] = np.log1p(B[c].fillna(0))
B = B.sort_values(['mid', 'A'], ascending=[True, False]).groupby('mid').head(25)
B = B[B.groupby('mid').is_truth.transform('max') == 1]
z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
rng = np.random.default_rng(0)
for strat in ('np', 'tims'):
    G = [g for _, g in B[B.stratum == strat].groupby('mid')]
    t_in = np.mean([g.loc[g.is_truth == 1, 'n_genus'].iloc[0] > 0 for g in G]); d_in = np.mean([(g.loc[g.is_truth == 0, 'n_genus'] > 0).mean() for g in G])
    print(f'{strat} n={len(G)} truth in LOTUS {t_in:.3f}  decoys in LOTUS {d_in:.3f}')
    def mrr(fn):
        return np.array([1 / (1 + np.flatnonzero(g.is_truth.values[np.argsort(-fn(g), kind="stable")])[0]) for g in G])
    base = mrr(lambda g: g.A.values)
    print(f'  base {base.mean():.4f}')
    for c in ('n_genus', 'n_refs'):
        for w in (0.1, 0.25, 0.5):
            v = mrr(lambda g: z(g.A.values) + w * z(g[c].values)); d = v - base
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(500)]
            print(f'  {c} w{w}: {v.mean():.4f} d {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]')
    print('  corr(n_genus, pop) over candidates', round(np.corrcoef(B[B.stratum == strat].n_genus, B[B.stratum == strat]['pop'].fillna(0))[0, 1], 3))
