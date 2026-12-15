"""Hard chemistry rule check: [M-H2O+H]+ / [M-2H2O+H]+ / [M-H2O-H]- need water-losable groups.
Counts, per adduct and library, the share of true structures with 0 (or <2) OH/COOH/NH-type donors."""
import pandas as pd, pyarrow.parquet as pq, numpy as np
from rdkit import Chem, RDLogger; RDLogger.DisableLog('rdApp.*')
from functools import lru_cache
PAT = {'OH': Chem.MolFromSmarts('[OX2H]'), 'NH': Chem.MolFromSmarts('[NX3;H1,H2]'), 'SH': Chem.MolFromSmarts('[SX2H]'),
       'ether_O': Chem.MolFromSmarts('[OX2;H0]([#6])[#6]')}
@lru_cache(None)
def cnt(s):
    m = Chem.MolFromSmiles(s)
    return None if m is None else tuple(len(m.GetSubstructMatches(p)) for p in PAT.values())
t = pq.read_table('data/train.parquet', columns=['adduct', 'ingest_lib', 'normalized_smiles', 'inchikey14']).to_pandas()
t = t[t.adduct.isin(['[M-H2O+H]+', '[M-2H2O+H]+', '[M-H2O-H]-', '[M+H]+'])].drop_duplicates(['adduct', 'inchikey14'])
t = t.sample(frac=1, random_state=0).groupby('adduct').head(20000)
c = t.normalized_smiles.map(cnt); t = t[c.notna()]; c = np.array(c[c.notna()].tolist())
t['oh'], t['nh'], t['sh'], t['eth'] = c.T
t['don'] = t.oh + t.nh + t.sh
for (a, lib), g in t.groupby(['adduct', t.ingest_lib.where(t.ingest_lib.isin(['enveda-180', 'enveda-np-examples']), 'other')]):
    print(f'{a:12s} {lib:20s} n={len(g):6d}  no_OH {np.mean(g.oh==0):.3f}  no_donor {np.mean(g.don==0):.3f}  OH<2 {np.mean(g.oh<2):.3f}')
