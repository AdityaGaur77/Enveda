"""Replay the NPX and E180X stages on the 12 real visible lists (the p524 decoded
submission_pre_* files), and count exposure of a tier C definition."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog('rdApp.*')
R = Path(__file__).resolve().parents[2]
O = R / 'analysis/deepseek/p524_kaggle_out'


def read(name):
    d = pd.read_csv(O / name, dtype=str, keep_default_na=False)
    return {m: [s for s in v.split(';') if s] for m, v in zip(d.molecule_id, d.smiles)}


def key14(s):
    try:
        m = Chem.MolFromSmiles(s)
        return (Chem.MolToInchiKey(m)[:14] or None) if m is not None else None
    except Exception:
        return None


before = read('submission_pre_npx.csv')
after = read('submission_pre_npf.csv')
e180 = read('submission_pre_e180x.csv')
npx_post = read('submission.csv')
cache = pd.read_parquet(R / 'analysis/deepseek/work/r14n_npx_cache.parquet').set_index('smiles')

real = [m for m in before if len(before[m]) >= 5]
print('rows', len(before), 'real lists (>=5 cands)', len(real))
print('multi-candidate rows also in e180?', sum(len(e180.get(m, [])) >= 5 for m in real))

# unique candidate SMILES and p
uniq = sorted({s for m in real for s in before[m]})
print('unique real-list candidates', len(uniq))
probe = pd.DataFrame({'smiles': uniq})
probe['key'] = [key14(s) for s in probe.smiles]
print('p coverage', np.mean(probe.smiles.isin(cache.index)))

# NPX fire structure at each lead
rows = []
for lead in (0.02, 0.05, 0.10, 0.20, 0.30):
    fires = 0
    mult = 0
    for m in real:
        smis = before[m]
        p = [None if s not in cache.index or pd.isna(cache.loc[s, 'p_np']) else float(cache.loc[s, 'p_np']) for s in smis]
        tab = [bool(cache.loc[s, 'in_table']) if s in cache.index else False for s in smis]
        p0 = p[0]
        cond = p0 is not None and p0 < lead and not tab[0]
        alt = [i for i in range(1, min(5, len(smis))) if tab[i] and p[i] is not None and p[i] > 0.60]
        mult += sum((x is not None and x < lead) for x in p)
        if cond and alt:
            fires += 1
    rows.append(dict(lead=lead, fires_12=fires, leaders_below=mult))
print(pd.DataFrame(rows).to_string(index=False))

# in_table / p profile per real list
for m in real:
    smis = before[m]
    p = [round(float(cache.loc[s, 'p_np']), 4) if s in cache.index else None for s in smis[:5]]
    tab = [bool(cache.loc[s, 'in_table']) if s in cache.index else None for s in smis[:5]]
    print(m, 'n', len(smis), 'p1-5', p, 'tab1-5', tab)

# tier C exposure in real lists
pm = pd.read_parquet(R / 'ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet')
t = pd.read_parquet(R / 'data/train.parquet', columns=['ingest_lib', 'inchikey14']).drop_duplicates()
e180k = set(t.loc[t.ingest_lib == 'enveda-180', 'inchikey14'].dropna())
othk = set(t.loc[~t.ingest_lib.isin(['enveda-180', 'enveda-np-examples']), 'inchikey14'].dropna())
nat = set(pm.loc[pm.src >= 2, 'key'].dropna())
npt = pd.read_parquet(O / 'natural_product_knowledge_table/natural_products.parquet', columns=['ik14', 'scorer_key'])
nat |= set(npt.ik14.dropna()) | set(npt.scorer_key.dropna())
c0 = set(pm.loc[pm.src == 1, 'key'].dropna())
keys = [key14(s) for m in real for s in before[m]]
print('real-list candidates: in A', sum(k in (e180k - nat) for k in keys),
      'in B', sum(k in ((othk - e180k) - nat) for k in keys),
      'in C0', sum(k in (c0 - nat - e180k - othk) for k in keys),
      'unkeyed', sum(k is None for k in keys))
