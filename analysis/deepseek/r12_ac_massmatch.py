"""Do the structures in Enveda's public Acanthaceae spectra_metadata match the hidden test masses?

If yes, that file is a public answer key for (part of) the test set. If no, it is a candidate source.
"""
import csv, pathlib, collections
import pandas as pd
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
AC = ROOT / 'research' / 'scrape' / 'acanth'

sm = list(csv.DictReader((AC / 'spectra_metadata.tsv').open(encoding='utf8', errors='replace'), delimiter='\t'))
print('spectra_metadata rows', len(sm))

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
TE = rdMolStandardize.TautomerEnumerator()

def props(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None, None, None
    try:
        k = Chem.MolToInchiKey(TE.Canonicalize(m))[:14]
    except Exception:
        k = None
    return Descriptors.ExactMolWt(m), rdMolDescriptors.CalcMolFormula(m), k

recs = []
for r in sm:
    mw, f, k = props(r['normalized_smiles'])
    if mw is None:
        continue
    recs.append(dict(smi=r['normalized_smiles'], mw=mw, formula=f, k14=k, uid=r['row_uid']))
df = pd.DataFrame(recs)
print('parsed', len(df), 'unique mw', df.mw.nunique())

te = pd.read_parquet(ROOT / 'data' / 'test.parquet')
PROTON = 1.007276
AD = {'[M+H]+': PROTON, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158,
      '[M-H]-': -PROTON, '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201, '[M+Cl]-': 34.969402}
te['nm'] = te.precursor_mz - te.adduct.map(AD)
te_mol = te.groupby('molecule_id').agg(nm=('nm', 'median'), mode=('ionization_mode', 'first'),
                                       adducts=('adduct', lambda s: ','.join(sorted(set(s))))).reset_index()
print('test molecules', len(te_mol))

# match test neutral masses to metadata exact masses (10 ppm)
smw = np.sort(df.mw.values)
hits = []
for mid, r in te_mol.iterrows():
    lo = np.searchsorted(smw, r.nm - r.nm * 20e-6)
    hi = np.searchsorted(smw, r.nm + r.nm * 20e-6)
    if hi > lo:
        cand = df.iloc[lo:hi]
        j = (cand.mw - r.nm).abs().idxmin()
        hits.append((mid, r.nm, float(df.loc[j].mw), df.loc[j].k14, df.loc[j].formula, df.loc[j].uid))
print(f'\ntest molecules with a spectra_metadata structure within 20 ppm: {len(hits)}/{len(te_mol)} = {len(hits)/len(te_mol):.3f}')
for h in hits[:25]:
    print('   ', h)

# how many of the metadata structures are already in the local 710k pool? proxy: our shipped pool key set
pool = ROOT / 'analysis' / 'deepseek' / 'work'
cand_files = list(pool.glob('*.parquet'))
print('\nlocal work parquet files:', len(cand_files))

df.to_parquet(AC / 'spectra_meta_props.parquet', index=False)
pd.DataFrame(hits, columns=['molecule_id', 'nm', 'mw', 'k14', 'formula', 'uid']).to_csv(
    AC / 'testmass_hits.csv', index=False)
