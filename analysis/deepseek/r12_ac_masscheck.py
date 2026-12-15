"""Ground truth for the public tables: is library_mz the mass of the library compound we resolved?

For every libIdent row:
  library_mz  vs  exact mass of library_SMILES (and of the OMETA uid structure in spectra_metadata).
Also: is PEPMASS the neutral mass (M) or the ion m/z?
"""
import csv, pathlib, collections
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
RDLogger.DisableLog('rdApp.*')

ROOT = pathlib.Path(__file__).resolve().parents[2]
AC = ROOT / 'research' / 'scrape' / 'acanth'
PROTON = 1.007276

smeta = {}
with (AC / 'spectra_metadata.tsv').open(encoding='utf8', errors='replace') as f:
    for r in csv.DictReader(f, delimiter='\t'):
        smeta[r['row_uid']] = r['normalized_smiles']

def mw(s):
    m = Chem.MolFromSmiles(s)
    return None if m is None else Descriptors.ExactMolWt(m)

rows = []
for fn in ('libIdent_pos.tsv', 'libIdent_neg.tsv'):
    with (AC / fn).open(encoding='utf8', errors='replace') as f:
        for r in csv.DictReader(f, delimiter='\t'):
            r['file'] = fn
            rows.append(r)
print('total libIdent rows', len(rows))

stats = collections.defaultdict(list)
for r in rows:
    lz = float(r['library_mz']); qz = float(r['query_mz'])
    smi = r['library_SMILES']
    src = 'lib_smiles'
    if not smi:
        nm = r['library_compound_name']
        if nm in smeta:
            smi = smeta[nm]; src = 'ometa_uid'
        else:
            src = 'unresolved'
    m = mw(smi) if smi else None
    if m is None:
        stats[(src, 'no_struct')].append(1); continue
    # library_mz as ion m/z -> neutral = lz - proton; as neutral -> lz
    d_neutral = abs(lz - m)
    d_ion = abs((lz - PROTON) - m)
    which = 'neutral' if d_neutral < d_ion else 'ion'
    stats[(src, which)].append(min(d_neutral, d_ion) / m * 1e6)

for k in sorted(stats, key=str):
    v = np.array(stats[k])
    print(f'  {k}: n={len(v)} median ppm {np.median(v):.1f} frac<10ppm {np.mean(v<10):.3f}')

# Now the OMETA-uid branch: does the uid structure in spectra_metadata have the mass of the match?
print('\n--- OMETA uid branch ---')
d = []
for r in rows:
    if r['library_SMILES']:
        continue
    nm = r['library_compound_name']
    if nm not in smeta:
        continue
    m = mw(smeta[nm]); lz = float(r['library_mz'])
    d.append(min(abs(lz - m), abs(lz - PROTON - m)) / m * 1e6)
d = np.array(d)
print(f'  n={len(d)} median ppm {np.median(d):.1f} frac<10ppm {np.mean(d<10):.3f} frac<100ppm {np.mean(d<100):.3f}')

# PEPMASS semantics
pos = pd.read_parquet(AC / 'relaxed_pos_lean.parquet')
neg = pd.read_parquet(AC / 'relaxed_neg_lean.parquet')
feat = pd.concat([pos, neg], ignore_index=True)
fid2ppm = dict(zip(feat.FEATURE_ID.astype(int), feat.PEPMASS.values))
dd = []
for r in rows:
    qs = int(r['query_scan'])
    if qs in fid2ppm:
        dd.append(fid2ppm[qs] - float(r['query_mz']))
dd = np.array(dd)
print(f'\nPEPMASS - query_mz: median {np.median(dd):.4f} (proton={PROTON}) p10 {np.percentile(dd,10):.4f} p90 {np.percentile(dd,90):.4f}')
print('  => PEPMASS is the NEUTRAL mass M if the offset is +proton (query_mz = [M+H]+).')
