"""Verify the v66 SIM rank_rows are a usable strong base: pre-fusion order, ICE/GL scores, and whether the
fusion arithmetic reproduces the logged fused_rank."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

rows = []
for i in range(6):
    d = ROOT / 'work' / f'out_v66-sim{i}'
    df = pd.read_parquet(d / 'rank_rows.parquet')
    df['shard'] = i
    rows.append(df)
R = pd.concat(rows, ignore_index=True)
print('rows', len(R), 'mids', R.mid.nunique(), 'rows/mol', len(R) / R.mid.nunique())

print('non-null fraction:', {c: round(float(R[c].notna().mean()), 4)
                             for c in ('ice', 'gl', 'gl_main', 'gl_stock', 'gl_x0', 'pop', 'lib_max',
                                       'fused_rank', 'final_rank', 'sub_rank', 'v_rank', 'e_rank', 'pc_rank')})
print('final_rank == sub_rank everywhere?', bool((R.final_rank == R.sub_rank).all()))
print('is_truth per mol', R.groupby('mid').is_truth.sum().value_counts().to_dict())

g = R[R.mid == 'm_s01fb8'].sort_values('final_rank')
print(g[['smiles', 'final_rank', 'sub_rank', 'fused_rank', 'ice', 'gl', 'gl_stock']].to_string())
print()

# per-molecule structure
bad = []
agree = tot = 0
base_rr, kz_rr = [], []
for mid, d in R.groupby('mid'):
    d = d.sort_values('final_rank')
    fr = list(d.final_rank)
    if fr != list(range(len(d))):
        bad.append((mid, fr[:5], len(d)))
        continue
    smis, fms = list(d.smiles), list(d.formula)
    ice = dict(zip(smis, [None if pd.isna(v) else float(v) for v in d.ice]))
    gl = dict(zip(smis, [None if pd.isna(v) else float(v) for v in d.gl]))
    n = len(smis)
    o = gl_fuse.rerank_multi(smis, None, [1.0 / (i + 1) for i in range(n)], fms, [ice, gl],
                             [1.0, 1.5], top_n=40, min_covered=2)
    got = [smis[i] for i in o]
    want = list(d.sort_values('fused_rank').smiles)
    tot += 1
    agree += int(got == want)
    t = int(d.is_truth.values.argmax()) if d.is_truth.sum() else -1
    # truth index in base order and in the reproduced fused order
    base_rr.append(1.0 / (t + 1) if t >= 0 and t < 25 else 0.0)
    r = got.index(smis[t]) + 1 if t >= 0 else 999
    kz_rr.append(1.0 / r if r <= 25 else 0.0)
print('order-by-final_rank failures:', len(bad), bad[:3])
print(f'rerank([1.0,1.5], t40) reproduces fused order: {agree}/{tot}')
print(f'base MRR@25 {np.mean(base_rr):.4f}   reproduced-fusion MRR@25 {np.mean(kz_rr):.4f}')
sr = pd.read_csv(ROOT / 'work/out_v66-sim0/sim_ranks.csv')
print('shard0 logged MRR', float(sr.rr.mean()), 'n', len(sr))
