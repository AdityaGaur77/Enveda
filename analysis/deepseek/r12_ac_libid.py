"""How much signal is in Enveda's public Acanthaceae library-identification table for the hidden test?

For each of the 400 test molecules:
  - features (from the public relaxed feature tables) within 5 / 10 ppm of its neutral mass
  - of those, how many carry a library identification (structure + cosine), and which library
Null: random feature subsets of the same size drawn from the same feature table.
Also splits by library name to flag NIST-derived rows (host-prohibited).
"""
import csv, gzip, pathlib, collections, json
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
te_mol = te.groupby('molecule_id').agg(nm=('nm', 'median'), mode=('ionization_mode', 'first'),
                                       adducts=('adduct', lambda s: ','.join(sorted(set(s))))).reset_index()
tm = te_mol.nm.values

# feature tables (lean)
pos = pd.read_parquet(AC / 'relaxed_pos_lean.parquet')
neg = pd.read_parquet(AC / 'relaxed_neg_lean.parquet')
feat = pd.concat([pos, neg], ignore_index=True)
print('features', len(feat))
fid2ppm = dict(zip(feat.FEATURE_ID.astype(int), feat.PEPMASS.values))
feat_ppm = np.sort(feat.PEPMASS.values)

# library identifications
ann = collections.defaultdict(list)
for fn, mode in (('libIdent_pos.tsv', 'positive'), ('libIdent_neg.tsv', 'negative')):
    with (AC / fn).open(encoding='utf8', errors='replace') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            ann[int(r['query_scan'])].append((mode, r['library_name'], float(r['cosine']),
                                              r['library_InChIKey'], r['library_compound_name']))
ann_fids = np.array(sorted(ann))
ann_ppm = np.array([fid2ppm[i] for i in ann_fids])
ann_ppm_sorted = np.sort(ann_ppm)
print('annotated features', len(ann_fids))

def cover(masses, tol):
    out = []
    for x in masses:
        lo = np.searchsorted(masses, x * (1 - tol * 1e-6))
        hi = np.searchsorted(masses, x * (1 + tol * 1e-6))
        out.append((lo, hi))
    return out

rng = np.random.default_rng(0)
for tol in (5, 10):
    obs = cover(ann_ppm_sorted, tol)
    n_cov = int(sum(1 for lo, hi in obs if hi > lo))
    # null: random feature subsets
    nulls = []
    for _ in range(300):
        idx = rng.choice(len(feat_ppm), size=len(ann_fids), replace=False)
        sub = np.sort(feat_ppm[idx])
        c = cover(sub, tol)
        nulls.append(sum(1 for lo, hi in c if hi > lo))
    nulls = np.array(nulls)
    z = (n_cov - nulls.mean()) / (nulls.std() or 1)
    p = float((nulls >= n_cov).mean())
    print(f'\ntol {tol} ppm: test molecules with >=1 ANNOTATED public feature: {n_cov}/400 '
          f'= {n_cov/400:.3f}; null {nulls.mean():.2f}±{nulls.std():.2f} z={z:.1f} p={p:.4f}')

# best (highest-cosine) identification per covered test molecule, and library mix
rows = []
for mid, x, mode, adducts in zip(te_mol.molecule_id, tm, te_mol['mode'], te_mol.adducts):
    lo = np.searchsorted(ann_ppm_sorted, x * (1 - 10e-6))
    hi = np.searchsorted(ann_ppm_sorted, x * (1 + 10e-6))
    ids = []
    for i in ann_fids[lo:hi]:
        for rec in ann[i]:
            ids.append(rec)
    if not ids:
        continue
    ids.sort(key=lambda r: -r[2])
    rows.append(dict(molecule_id=mid, nm=x, mode=mode, adducts=adducts, n_ids=len(ids),
                     best_lib=ids[0][1], best_cos=ids[0][2], best_key=ids[0][3],
                     best_name=ids[0][4],
                     libs=';'.join(sorted({i[1] for i in ids}))))
D = pd.DataFrame(rows)
D.to_csv(AC / 'test_annotated_features.csv', index=False)
print(f'\ncovered test molecules (10 ppm, any annotation): {len(D)}')
if len(D):
    print('best-cosine distribution:', np.percentile(D.best_cos, [10, 50, 90]).round(3))
    print('mode split:', D['mode'].value_counts().to_dict())
    print('top libraries among best hits:', collections.Counter(D.best_lib).most_common(12))
    print('\nrows:')
    print(D[['molecule_id', 'nm', 'mode', 'best_lib', 'best_cos', 'best_name']].to_string(index=False))
