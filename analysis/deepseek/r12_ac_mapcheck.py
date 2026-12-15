"""Verify the feature<->identification mapping in Enveda's public tables.

Checks:
  1. Does query_scan index the relaxed feature table (compare query_mz vs PEPMASS at FEATURE_ID=query_scan)?
  2. Does library_mz agree with query_mz (i.e. is the identification mass-consistent)?
  3. Are the identifications' library_mz values distributed like the test masses at all?
"""
import csv, pathlib, collections
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
AC = ROOT / 'research' / 'scrape' / 'acanth'

pos = pd.read_parquet(AC / 'relaxed_pos_lean.parquet')
neg = pd.read_parquet(AC / 'relaxed_neg_lean.parquet')
feat = pd.concat([pos, neg], ignore_index=True)
fid2ppm = dict(zip(feat.FEATURE_ID.astype(int), feat.PEPMASS.values))
print('feature id range', feat.FEATURE_ID.min(), feat.FEATURE_ID.max(), 'n', len(feat))

for fn in ('libIdent_pos.tsv', 'libIdent_neg.tsv'):
    rows = list(csv.DictReader((AC / fn).open(encoding='utf8', errors='replace'), delimiter='\t'))
    print(f'\n=== {fn}: {len(rows)} rows')
    dppm, dq, dlib = [], [], []
    in_feat = 0
    for r in rows:
        qs = int(r['query_scan'])
        qmz = float(r['query_mz'])
        lmz = float(r['library_mz'])
        if qs in fid2ppm:
            in_feat += 1
            dppm.append(abs(fid2ppm[qs] - qmz))
            dlib.append(abs(lmz - qmz))
        dq.append(qmz)
    print(f'  query_scan values found as FEATURE_ID: {in_feat}/{len(rows)}')
    if dppm:
        dppm = np.array(dppm); dlib = np.array(dlib)
        print(f'  |PEPMASS[FEATURE_ID=query_scan] - query_mz|: median {np.median(dppm):.6f} '
              f'p90 {np.percentile(dppm,90):.6f} max {dppm.max():.4f}')
        print(f'  |library_mz - query_mz|: median {np.median(dlib):.6f} p90 {np.percentile(dlib,90):.6f}')
        print(f'  frac library_mz==query_mz (rounded 3dp): {np.mean(dlib < 0.002):.3f}')
    q = np.array(dq)
    print(f'  query_mz range {q.min():.3f}..{q.max():.3f}; frac in [246,439]: {np.mean((q>=246)&(q<=439)):.3f}')

# Feature id -> is it a *scan* index into the MGF? check gaps
fids = np.sort(feat.FEATURE_ID.unique())
print('\nfeature ids contiguous?', bool(np.all(np.diff(fids) == 1)), 'max', fids.max())
print('first 10 ids', fids[:10])
