"""Q1: is COCONUT-2026-10 fully inside our 710k pool?  Q2: pool mass coverage vs the hidden 157-1159 Da range.
Q3: are the 3,719 Enveda-180-not-in-train structures inside COCONUT-2026-10 (i.e. would a COCONUT
    injection also recover them)?"""
import pathlib, json, collections
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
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


P = pd.read_parquet(EXT / 'ahmedberatozer__casmi26-v2-pool' / 'pool_meta.parquet')
pool_keys = set(P.key.astype(str))
print(f'pool {len(P)} rows, src counts {P.src.value_counts().to_dict()}')

# ---- pool mass coverage ----
print('\n=== pool mass coverage (exact mass column) ===')
pm = P.mass.astype(float)
print('pool mass: min %.2f p50 %.2f p90 %.2f p99 %.2f max %.2f' % (
    pm.min(), pm.median(), pm.quantile(.9), pm.quantile(.99), pm.max()))
bins = [(157, 250), (250, 350), (350, 450), (450, 600), (600, 800), (800, 1000), (1000, 1160)]
for lo, hi in bins:
    m = (pm >= lo) & (pm < hi)
    print(f'  [{lo},{hi}): {int(m.sum()):>7} rows   src {P.src[m].value_counts().to_dict()}')

# ---- COCONUT-2026-10 coverage ----
print('\n=== COCONUT-2026-10 keys vs pool ===')
CK = pd.read_parquet(EXT / 'yangkuangou__coconut-2026-10-casmi26-keys' / 'coconut_casmi26_keys.parquet')
print('rows', len(CK))
CK['mass'] = pd.to_numeric(CK.exact_mass, errors='coerce')
mass_bearing = CK[CK.mass > 0].copy()
print('mass-bearing rows', len(mass_bearing))
ck_raw_in_pool = mass_bearing.official_key14.astype(str).isin(pool_keys)
print('raw-key in pool: %d / %d = %.4f' % (ck_raw_in_pool.sum(), len(mass_bearing), ck_raw_in_pool.mean()))
print('  their mass profile:', mass_bearing[ck_raw_in_pool].mass.describe()[['min', '50%', 'max']].to_dict())
print('  NOT in pool mass profile:', mass_bearing[~ck_raw_in_pool].mass.describe()[['min', '50%', 'max']].to_dict())

# canonical comparison for the not-in-pool subset (canonicalise the COCONUT key via its SMILES)
notp = mass_bearing[~ck_raw_in_pool]
print('canonicalising %d not-in-pool COCONUT structures...' % len(notp))
canon_hits = 0
canon_rows = []
for s, k, m in zip(notp.smiles.astype(str), notp.official_key14.astype(str), notp.mass):
    c = canon14(s)
    if c is None:
        continue
    hit = c in pool_keys
    canon_hits += hit
    canon_rows.append((c, s, float(m), hit))
print('canonical key in pool: %d / %d = %.4f' % (canon_hits, len(canon_rows),
                                               canon_hits / max(1, len(canon_rows))))
cn = pd.DataFrame(canon_rows, columns=['canon14', 'smiles', 'mass', 'in_pool'])
cn.to_parquet(W / 'r12_coconut2026_notinpool.parquet', index=False)
print('truly missing (canonical, not in pool): %d' % (~cn.in_pool).sum())
mis = cn[~cn.in_pool]
if len(mis):
    print('  their mass profile:', mis.mass.describe()[['min', '25%', '50%', '75%', 'max']].to_dict())
    print('  in hidden mass range 157-1160: %d' % ((mis.mass >= 157) & (mis.mass <= 1160)).sum())
    print('  examples:', mis.smiles.head(6).tolist())
    # do these look like natural products? compare against pool np_likeness
    if 'np_likeness' in P.columns:
        print('  pool np_likeness median %.3f' % P.np_likeness.median())

# ---- e180-not-in-train vs COCONUT-2026-10 ----
print('\n=== e180-not-in-train vs COCONUT-2026-10 ===')
E = pd.read_parquet(EXT / 'e180nit' / 'e180_not_in_train.parquet')
ek = set(E.ik14.astype(str))
ck_keys = set(CK.official_key14.astype(str))
print('e180nit structures in COCONUT-2026-10 (raw key):', len(ek & ck_keys), '/', len(ek))
ecanon = {}
for s in E.smiles.astype(str).unique():
    c = canon14(s)
    if c:
        ecanon[c] = s
ck_canon = set()
for s, k in zip(CK.smiles.astype(str), CK.official_key14.astype(str)):
    c = canon14(s)
    if c:
        ck_canon.add(c)
print('e180nit (canonical) in COCONUT-2026-10 (canonical):', len(set(ecanon) & ck_canon), '/', len(ecanon))
print('e180nit canonical in pool:', len(set(ecanon) & pool_keys))
