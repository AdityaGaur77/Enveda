"""Resolve the 24 covered test molecules to concrete structures via Enveda's public tables.

Chain A (direct):  test neutral mass -> public feature (10 ppm) -> library identification
                   -> library_InChIKey / library_SMILES.
Chain B (OMETA):   library_compound_name is an Enveda row_uid -> spectra_metadata.tsv -> structure.

Then: mass check of the resolved structure against the test neutral mass; pool membership
(by InChIKey14 canonical and by SMILES); train-library membership (leak check).
"""
import csv, pathlib, collections, json
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
TE = rdMolStandardize.TautomerEnumerator()

ROOT = pathlib.Path(__file__).resolve().parents[2]
AC = ROOT / 'research' / 'scrape' / 'acanth'
W = ROOT / 'analysis' / 'deepseek' / 'work'

def props(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None, None, None
    try:
        k = Chem.MolToInchiKey(TE.Canonicalize(m))[:14]
    except Exception:
        k = None
    return Descriptors.ExactMolWt(m), rdMolDescriptors.CalcMolFormula(m), k

# spectra_metadata structure table (uid -> structure)
smeta = {}
with (AC / 'spectra_metadata.tsv').open(encoding='utf8', errors='replace') as f:
    for r in csv.DictReader(f, delimiter='\t'):
        smeta[r['row_uid']] = r['normalized_smiles']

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

pm = pd.read_parquet(ROOT / 'ext' / 'ahmedberatozer__casmi26-v2-pool' / 'pool_meta.parquet')
pool_key = set(pm.key.astype(str))
pool_smi = set(pm.smiles.astype(str))

tr = pd.read_parquet(ROOT / 'data' / 'train.parquet', columns=['ingest_lib', 'normalized_smiles', 'inchikey14'])
tr_keys = {}
for lib, grp in tr.groupby('ingest_lib'):
    tr_keys[lib] = set(grp.inchikey14.astype(str))
tr_smi = set(tr.normalized_smiles.dropna().astype(str))
all_train_keys = set().union(*tr_keys.values())

rows = []
for mid, x in zip(te_mol.molecule_id, tm):
    lo = np.searchsorted(ann_ppm, x * (1 - 10e-6)); hi = np.searchsorted(ann_ppm, x * (1 + 10e-6))
    ids = []
    for i in ann_fids[lo:hi]:
        ids += ann[i]
    if not ids:
        continue
    ids.sort(key=lambda r: -float(r['cosine']))
    for rank, b in enumerate(ids[:6]):
        smi, key14, src = '', '', ''
        if b['library_SMILES']:
            smi = b['library_SMILES']
            src = 'library_smiles'
        elif b['library_InChIKey']:
            key14 = b['library_InChIKey'][:14]
            src = 'library_key'
        else:
            nm = b['library_compound_name']
            if nm in smeta:
                smi = smeta[nm]
                src = 'ometa_uid->spectra_metadata'
        mw = formula = k14 = None
        if smi:
            mw, formula, k14 = props(smi)
        elif key14:
            k14 = key14
        rows.append(dict(molecule_id=mid, nm=x, ann_rank=rank, lib=b['library_name'],
                         cos=float(b['cosine']), name=b['library_compound_name'], src=src,
                         smi=smi, mw=mw, formula=formula, k14=k14,
                         ppm=(abs(mw - x) / x * 1e6 if mw else np.nan),
                         in_pool=(k14 in pool_key) if k14 else False,
                         in_pool_smi=(smi in pool_smi) if smi else False,
                         in_train=(k14 in all_train_keys) if k14 else False))
D = pd.DataFrame(rows)
D.to_csv(AC / 'test_annotated_resolved.csv', index=False)
print(f'rows {len(D)}; resolved with a structure: {D.smi.ne("").sum()}; with a key only: '
      f'{((D.smi == "") & D.k14.ne("")).sum()}')
R = D[D.smi != ''].copy()
print('\n--- resolved structures, ppm vs test neutral mass ---')
print(R[['molecule_id', 'nm', 'lib', 'cos', 'ppm', 'formula', 'k14', 'in_pool', 'in_pool_smi',
         'in_train', 'src']].to_string(index=False))
good = R[R.ppm <= 10]
print(f'\nresolved AND mass-consistent (<=10 ppm): {len(good)} molecules; '
      f'in our 710k pool: {good.in_pool.sum()}; not in pool: {(~good.in_pool).sum()}; '
      f'also a train key (leak): {good.in_train.sum()}')
print(good[['molecule_id', 'nm', 'lib', 'cos', 'ppm', 'formula', 'k14', 'in_pool', 'in_train',
            'name']].to_string(index=False))
print('\nsource mix:', collections.Counter(R.src).most_common())
print('library mix (resolved):', collections.Counter(R.lib).most_common())
