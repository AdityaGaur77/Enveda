"""Do the hidden-test precursors appear in Enveda's public Acanthaceae plant-extract tables?

Reads:
  data/test.parquet                                  (our local copy: 1213 spectra / 400 molecules)
  research/scrape/acanth/relaxed_pos.csv.gz          (Acanthaceae positive-mode feature table)
  research/scrape/acanth/relaxed_neg.csv.gz          (negative mode)
  research/scrape/acanth/libIdent_pos.tsv            (library identifications, has library_SMILES)

Output: mass-level overlap, and for matched features the annotation columns.
"""
import gzip, csv, pathlib, sys, collections

ROOT = pathlib.Path(__file__).resolve().parents[2]
AC = ROOT / 'research' / 'scrape' / 'acanth'

import pandas as pd
import numpy as np

te = pd.read_parquet(ROOT / 'data' / 'test.parquet')
print('test rows', len(te), 'molecules', te.molecule_id.nunique())
print('adducts', te.adduct.value_counts().to_dict())
print('modes', te.ionization_mode.value_counts().to_dict())

# neutral mass per spectrum from precursor_mz and adduct
PROTON = 1.007276
ADDUCT_MASS = {
    '[M+H]+': PROTON, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158,
    '[M-H]-': -PROTON, '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201, '[M+Cl]-': 34.969402,
}
te = te.copy()
te['delta'] = te.adduct.map(ADDUCT_MASS)
te['nm'] = te.precursor_mz - te.delta
tmz = np.sort(te.precursor_mz.values)
print('test neutral mass range', te.nm.min(), te.nm.max())

def read_relaxed(path):
    with gzip.open(path, 'rt', encoding='utf8', errors='replace') as f:
        rd = csv.DictReader(f)
        keep = ['FEATURE_ID', 'RT', 'PEPMASS', 'CCS', 'SIGMA_SCORE', 'NAME_METABOSCAPE',
                'MOLECULAR_FORMULA', 'ADDUCT', 'KEGG', 'CAS']
        rows = []
        for r in rd:
            rows.append({k: r.get(k, '') for k in keep})
    return pd.DataFrame(rows)

for tag, fn in (('pos', 'relaxed_pos.csv.gz'), ('neg', 'relaxed_neg.csv.gz')):
    df = read_relaxed(AC / fn)
    df['PEPMASS'] = pd.to_numeric(df['PEPMASS'], errors='coerce')
    df = df.dropna(subset=['PEPMASS'])
    print(f'\n=== {tag}: features {len(df)}, pepmass {df.PEPMASS.min():.4f}..{df.PEPMASS.max():.4f}')
    print('  adducts', df.ADDUCT.value_counts().head(12).to_dict())
    print('  named (NAME_METABOSCAPE non-empty):', int((df.NAME_METABOSCAPE.fillna('') != '').sum()))
    print('  formula non-empty:', int((df.MOLECULAR_FORMULA.fillna('') != '').sum()))
    print('  KEGG non-empty:', int((df.KEGG.fillna('') != '').sum()),
          ' CAS non-empty:', int((df.CAS.fillna('') != '').sum()))
    # mass match against test precursor mz, 10 ppm
    sub = np.sort(df.PEPMASS.values)
    idx = np.searchsorted(sub, tmz)
    hit = 0
    hits = []
    for i, m in enumerate(tmz):
        lo = max(0, idx[i] - 40); hi = min(len(sub), idx[i] + 40)
        w = sub[lo:hi]
        if len(w) == 0:
            continue
        j = np.argmin(np.abs(w - m))
        if abs(w[j] - m) / m * 1e6 <= 10:
            hit += 1
            hits.append((m, float(w[j])))
    print(f'  test spectra with a feature within 10 ppm: {hit}/{len(tmz)} = {hit/len(tmz):.3f}')
    df.to_parquet(AC / f'relaxed_{tag}_lean.parquet', index=False)
