"""Proper null for the annotated-feature lead + current-pipeline impact on the 24 covered molecules.

Null: draw 3467 random features from the same 262729-feature table, count test masses covered.
Then: are the covered molecules ones our pipeline currently misses? (need our produced lists)
"""
import csv, pathlib, collections, json, glob, os
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]
AC = ROOT / 'research' / 'scrape' / 'acanth'
W = ROOT / 'analysis' / 'deepseek' / 'work'

te = pd.read_parquet(ROOT / 'data' / 'test.parquet')
PROTON = 1.007276
AD = {'[M+H]+': PROTON, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158,
      '[M-H]-': -PROTON, '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201, '[M+Cl]-': 34.969402}
te['nm'] = te.precursor_mz - te.adduct.map(AD)
te_mol = te.groupby('molecule_id').nm.median().reset_index()
tm = te_mol.nm.values

pos = pd.read_parquet(AC / 'relaxed_pos_lean.parquet')
neg = pd.read_parquet(AC / 'relaxed_neg_lean.parquet')
feat = pd.concat([pos, neg], ignore_index=True)
fid2ppm = dict(zip(feat.FEATURE_ID.astype(int), feat.PEPMASS.values))
feat_ppm = np.sort(feat.PEPMASS.values)

ann = collections.defaultdict(list)
for fn in ('libIdent_pos.tsv', 'libIdent_neg.tsv'):
    with (AC / fn).open(encoding='utf8', errors='replace') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            ann[int(r['query_scan'])].append(r)
ann_fids = np.array(sorted(ann))
ann_ppm = np.sort(np.array([fid2ppm[i] for i in ann_fids]))

def n_cover(masses, tol=10):
    lo = np.searchsorted(masses, tm * (1 - tol * 1e-6))
    hi = np.searchsorted(masses, tm * (1 + tol * 1e-6))
    return int((hi > lo).sum())

obs = n_cover(ann_ppm)
rng = np.random.default_rng(0)
nulls = []
for _ in range(500):
    idx = rng.choice(len(feat_ppm), size=len(ann_fids), replace=False)
    nulls.append(n_cover(np.sort(feat_ppm[idx])))
nulls = np.array(nulls)
print(f'annotated features {len(ann_fids)} of {len(feat)} ({len(ann_fids)/len(feat):.4f})')
print(f'observed covered test molecules: {obs}/400 = {obs/400:.3f}')
print(f'null (random features): {nulls.mean():.2f} +/- {nulls.std():.2f}  z={(obs-nulls.mean())/(nulls.std() or 1):.1f}  '
      f'p={(nulls>=obs).mean():.4f}')

# best annotation per covered test molecule, and whether the annotated key is in our pool
pm = pd.read_parquet(ROOT / 'ext' / 'ahmedberatozer__casmi26-v2-pool' / 'pool_meta.parquet')
pool_keys = set(pm.key.astype(str))
pool_smi = set(pm.smiles.astype(str))

rows = []
for mid, x in zip(te_mol.molecule_id, tm):
    lo = np.searchsorted(ann_ppm, x * (1 - 10e-6)); hi = np.searchsorted(ann_ppm, x * (1 + 10e-6))
    ids = []
    for i in ann_fids[lo:hi]:
        ids += ann[i]
    if not ids:
        continue
    ids.sort(key=lambda r: -float(r['cosine']))
    b = ids[0]
    rows.append(dict(molecule_id=mid, nm=x, lib=b['library_name'], cos=float(b['cosine']),
                     key=b['library_InChIKey'], smi=b['library_SMILES'], name=b['library_compound_name'],
                     n_ids=len(ids)))
D = pd.DataFrame(rows)
D['in_pool'] = D.key.isin(pool_keys)
D['in_pool_smi'] = D.smi.isin(pool_smi)
print(f'\ncovered {len(D)}; of the best hits, in our 710k pool by key: {D.in_pool.sum()}/{len(D)}, '
      f'by SMILES: {D.in_pool_smi.sum()}/{len(D)}')
D.to_csv(AC / 'test_annotated_best.csv', index=False)
print(D[['molecule_id', 'nm', 'lib', 'cos', 'key', 'in_pool', 'name']].to_string(index=False))
