"""Decompose MRR@25 into recall@25 x (MRR | found) on the hard bench, and get the truth's rank distribution."""
import io, sys
import numpy as np
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
pd.set_option('display.width', 250)
pd.set_option('display.max_columns', 80)

b = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\work\hardbench\baseline_ranks.parquet')
print('molecules', len(b))
print('stratum', b['stratum'].value_counts().to_dict())
print('truth_in_cap', b['truth_in_cap'].value_counts(dropna=False).to_dict())

# truth_win_rank: rank of truth inside the candidate window (1 = first). NaN = truth outside window / unknown
for col in ('nn', 'eng', 'rr8', 'pop', 'nn_pop', 'rr8_fused', 'nn_ctrl', 'nn_ens', 'ens_pop', 'rr8_fused_ens', 'frag_def'):
    r = pd.to_numeric(b[col], errors='coerce')
    ok = r.notna()
    if not ok.any():
        continue
    rr = np.where(r <= 25, 1.0 / r, 0.0)
    print(f'{col:15} n={ok.sum():5} top1={np.mean(r[ok] == 1):.3f} '
          f'recall25={np.mean(r[ok] <= 25):.3f} mrr25={np.mean(rr[ok]):.4f} '
          f'mrr|found={np.mean(rr[ok]) / max(1e-9, np.mean(r[ok] <= 25)):.3f} '
          f'median_rank={np.nanmedian(r[ok]):.1f} p90={np.nanpercentile(r[ok], 90):.0f}')

print()
print('truth rank histogram (rr8_fused_ens):')
r = pd.to_numeric(b['rr8_fused_ens'], errors='coerce').dropna()
bins = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 25), (26, 60), (61, 10**9)]
for lo, hi in bins:
    m = (r >= lo) & (r <= hi)
    print(f'  rank {lo:>3}-{hi if hi < 10**9 else "inf":>4}: {m.mean():.3f}  n={m.sum()}')
print(f'  NaN (truth not in window): {pd.to_numeric(b["rr8_fused_ens"], errors="coerce").isna().mean():.3f}')

print()
print('per-stratum recall25 / top1 (rr8_fused_ens):')
for s, g in b.groupby('stratum'):
    r = pd.to_numeric(g['rr8_fused_ens'], errors='coerce')
    print(f'  {str(s):12} n={len(g):5} top1={np.mean(r == 1):.3f} recall25={np.mean(r <= 25):.3f} '
          f'mrr25={np.mean(np.where(r <= 25, 1.0 / r, 0.0)):.4f} nan={r.isna().mean():.3f}')

print()
print('window size: ', b['n_window'].describe().round(1).to_dict())
print('n_same_formula:', b['n_same_formula'].describe().round(1).to_dict())
