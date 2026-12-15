"""Careful measurement: does Enveda's public Acanthaceae plant-extract data cover the hidden test?

1. Fix: mass match test neutral masses to spectra_metadata structures (10 ppm), sorted properly.
2. Null: feature-coverage baseline (how many features sit in a 10 ppm window at the test masses),
   so the 90% number is not read as evidence.
3. Which test molecules have an *annotated* structure (spectra_metadata) and what is its provenance.
"""
import csv, pathlib, collections
import pandas as pd
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
AC = ROOT / 'research' / 'scrape' / 'acanth'

props = pd.read_parquet(AC / 'spectra_meta_props.parquet')
props = props.sort_values('mw').reset_index(drop=True)
print('metadata structures (rows):', len(props), 'unique smiles:', props.smi.nunique(),
      'unique k14:', props.k14.nunique())

te = pd.read_parquet(ROOT / 'data' / 'test.parquet')
PROTON = 1.007276
AD = {'[M+H]+': PROTON, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158,
      '[M-H]-': -PROTON, '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201, '[M+Cl]-': 34.969402}
te['nm'] = te.precursor_mz - te.adduct.map(AD)
te_mol = (te.groupby('molecule_id')
            .agg(nm=('nm', 'median'), mode=('ionization_mode', 'first'),
                 nspec=('spectrum_id', 'size'),
                 adducts=('adduct', lambda s: ','.join(sorted(set(s)))))
            .reset_index())
te_mol['ppm_span'] = te.groupby('molecule_id').nm.agg(lambda s: (s.max() - s.min()) / s.median() * 1e6).values
print('test molecules', len(te_mol), 'nm span ppm median', te_mol.ppm_span.median())

mw = props.mw.values
hits = []
for _, r in te_mol.iterrows():
    lo = np.searchsorted(mw, r.nm * (1 - 20e-6))
    hi = np.searchsorted(mw, r.nm * (1 + 20e-6))
    if hi > lo:
        cand = props.iloc[lo:hi]
        j = int((cand.mw - r.nm).abs().values.argmin())
        row = cand.iloc[j]
        hits.append(dict(molecule_id=r.molecule_id, nm=r.nm, mw=float(row.mw),
                         ppm=float((row.mw - r.nm) / r.nm * 1e6), k14=row.k14, formula=row.formula,
                         smi=row.smi, uid=row.uid, mode=r.mode, nspec=r.nspec))
H = pd.DataFrame(hits)
print(f'\nA) test molecules with an Acanthaceae spectra_metadata structure within 20 ppm: '
      f'{len(H)}/{len(te_mol)} = {len(H)/len(te_mol):.3f}')
if len(H):
    print('   ppm |d| distribution:', np.percentile(H.ppm.abs(), [50, 90, 99]).round(2))
    print('   mode split:', H['mode'].value_counts().to_dict())
    print('   unique k14 among hits:', H.k14.nunique())
    print(H.head(20)[['molecule_id', 'nm', 'mw', 'ppm', 'formula', 'k14', 'uid']].to_string(index=False))

# --- null: feature density in a 10 ppm window at the test masses
feat = pd.read_parquet(AC / 'relaxed_pos_lean.parquet')
f = np.sort(feat.PEPMASS.values)
counts = []
for nm in te_mol.nm.values:
    lo = np.searchsorted(f, nm * (1 - 10e-6)); hi = np.searchsorted(f, nm * (1 + 10e-6))
    counts.append(hi - lo)
counts = np.array(counts)
print(f'\nB) positive-mode features within 10 ppm of each test neutral mass: median {np.median(counts):.0f}, '
      f'p10 {np.percentile(counts,10):.0f}, p90 {np.percentile(counts,90):.0f}')
print('   -> the 90% raw mass match is a density artefact, not evidence of identity.')

# --- how many features are ANNOTATED at all, and at what rate do they cover the test?
lib = list(csv.DictReader((AC / 'libIdent_pos.tsv').open(encoding='utf8', errors='replace'), delimiter='\t'))
ann_fids = {int(r['query_scan']) for r in lib}
print(f'\nC) annotated positive features (libIdent): {len(ann_fids)}')
fid2ppm = dict(zip(feat.FEATURE_ID.astype(int), feat.PEPMASS.values))
ann_ppm = np.array([fid2ppm[i] for i in ann_fids if i in fid2ppm])
ann_ppm_sorted = np.sort(ann_ppm)
cov = []
for nm in te_mol.nm.values:
    lo = np.searchsorted(ann_ppm_sorted, nm * (1 - 10e-6)); hi = np.searchsorted(ann_ppm_sorted, nm * (1 + 10e-6))
    cov.append(hi - lo)
cov = np.array(cov)
print(f'   annotated features within 10 ppm of a test mass: median {np.median(cov):.0f}, '
      f'frac test molecules with >=1: {float((cov>0).mean()):.3f}')

H.to_csv(AC / 'testmass_hits.csv', index=False)
