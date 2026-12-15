"""Coverage audit of three *host-permitted* stores against the shipped 710k pool.

Q1. ext/e180nit/e180_not_in_train.parquet  (Enveda-180 public release rows whose structure
    is NOT in train.parquet): are those 3,719 structures in our pool / PubChem / COCONUT?
    -> if mostly absent, a hidden class-1 molecule that lives only in the public remainder
       is currently unreachable by both candidate generation and library matching.

Q2. ext/yangkuangou__coconut-2026-10-casmi26-keys: how many of its mass-bearing keys are
    NOT in the pool? (pool src=3 has only 25,746 rows)

Q3. mass / adduct / polarity profile of each store vs the hidden-test description.
"""
import pathlib, json, collections
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
TE = rdMolStandardize.TautomerEnumerator()

ROOT = pathlib.Path(__file__).resolve().parents[2]
W = ROOT / 'analysis' / 'deepseek' / 'work'
EXT = ROOT / 'ext'


def canon14(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(TE.Canonicalize(m))[:14]
    except Exception:
        return Chem.MolToInchiKey(m)[:14]


# ---------------- pool ----------------
pool_path = EXT / 'ahmedberatozer__casmi26-v2-pool' / 'pool_meta.parquet'
P = pd.read_parquet(pool_path)
pool_keys = set(P.key.astype(str))
pool_smi = set(P.smiles.astype(str))
pool_by_key = {k: (s, f, m, src) for k, s, f, m, src in
               zip(P.key, P.smiles, P.formula, P.mass, P.src)}
print(f'pool rows {len(P)} keys {len(pool_keys)} smi {len(pool_smi)}')

# ---------------- Q1: e180 not in train ----------------
print('\n=== Q1 e180_not_in_train ===')
E = pd.read_parquet(EXT / 'e180nit' / 'e180_not_in_train.parquet')
print('rows', len(E), 'cols', list(E.columns))
print('unique ik14', E.ik14.nunique(), 'unique smiles', E.smiles.astype(str).nunique())
print('adducts:', E.adduct.value_counts().head(12).to_dict())
print('modes:', E['mode'].value_counts().to_dict())

ek = sorted(set(E.ik14.astype(str)))
ecan = {}
for s in E.smiles.astype(str).unique():
    k = canon14(s)
    if k:
        ecan[k] = s
print('canonicalisable structures:', len(ecan))
in_pool_raw = sum(1 for k in ek if k in pool_keys)
in_pool_canon = sum(1 for k in ecan if k in pool_keys)
print(f'ik14 in pool (raw key compare): {in_pool_raw}/{len(ek)}')
print(f'canonical key in pool:         {in_pool_canon}/{len(ecan)}')
smi_in_pool = sum(1 for s in set(E.smiles.astype(str)) if s in pool_smi)
print(f'verbatim SMILES in pool:       {smi_in_pool}/{E.smiles.astype(str).nunique()}')
miss = [k for k in ecan if k not in pool_keys]
print('MISSING from pool:', len(miss))
if miss:
    mm = [ecan[k] for k in miss]
    mws = []
    for s in mm:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            mws.append(Descriptors.ExactMolWt(m))
    print('  missing structures mass: median %.3f  min %.3f max %.3f' % (
        np.median(mws), np.min(mws), np.max(mws)))
    print('  examples:', mm[:8])
    E.to_parquet(W / 'r12_e180nit.parquet', index=False)
    pd.DataFrame(dict(key=miss, smiles=[ecan[k] for k in miss])).to_parquet(
        W / 'r12_e180nit_missing.parquet', index=False)

# do the missing ones look like natural products? (pool np_likeness distribution as reference)
if 'np_likeness' in P.columns:
    print('  pool np_likeness median %.3f' % P.np_likeness.median())

# ---------------- Q2: COCONUT 2026-10 keys ----------------
print('\n=== Q2 coconut-2026-10 keys ===')
CK = pd.read_parquet(EXT / 'yangkuangou__coconut-2026-10-casmi26-keys' / 'coconut_casmi26_keys.parquet')
print('rows', len(CK), 'cols', list(CK.columns))
print(CK.head(3).to_string())
keycol = 'key' if 'key' in CK.columns else ('inchikey14' if 'inchikey14' in CK.columns else None)
if keycol:
    masscol = 'mass' if 'mass' in CK.columns else ('monoisotopic_mass' if 'monoisotopic_mass' in CK.columns else None)
    print('key col', keycol, 'mass col', masscol)
    if masscol:
        m = CK[masscol].notna() & (CK[masscol] > 0)
        sub = CK[m]
        hit = sub[keycol].astype(str).isin(pool_keys).mean()
        print(f'mass-bearing rows {len(sub)}; raw-key in pool: {hit:.3f} '
              f'({int(sub[keycol].astype(str).isin(pool_keys).sum())})')
        print('  mass range', float(sub[masscol].min()), float(sub[masscol].max()))
