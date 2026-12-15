"""Build the vendor NP catalog table: MEGx + Selleck + NATx + MACROx, deduped by InChIKey14.

Columns: ik14, smiles, formula, mass (exact monoisotopic), cat, prio, in_train, in_pool
prio: catalog priority for ties (MEGx 0, Selleck 1, NATx 2, MACROx 3)
in_train: the connectivity block already has reference spectra in train.parquet
in_pool:  the connectivity block is in the public v4 pipeline pool (train + COCONUT)
"""
import os, json
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
RDLogger.DisableLog('rdApp.*')

AC = r'C:\Users\adity\Downloads\Enveda\data\analyticon'
SE = r'C:\Users\adity\Downloads\Enveda\data\selleck'
OUT = r'C:\Users\adity\Downloads\Enveda\kaggle\ds_vcat'
POP = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-pubchem-popularity-prior\pool_popularity.csv'
T = r'C:\Users\adity\AppData\Local\Temp\opencode'

SRC = [
    ('MEGx', 0, os.path.join(AC, 'MEGx_Release_2026_09_01', 'MEGx_Release_2026_09_01_All_6642_cpds.sdf')),
    ('Selleck', 1, os.path.join(SE, 'selleck_np.sdf')),
    ('NATx', 2, os.path.join(AC, 'NATx_Release_2026_09_01', 'NATx_Release_2026_09_01_All_32634_cpds.sdf')),
    ('MACROx', 3, os.path.join(AC, 'MACROx_Release_2026_09_01', 'MACROx_Release_2026_09_01_All_3950_cpds.sdf')),
]

train = json.load(open(os.path.join(T, 'train_lib_keys.json')))
train_all = set()
for v in train.values():
    train_all |= set(v)
pool = set(pd.read_csv(POP, usecols=['inchikey14'])['inchikey14'].dropna().astype(str))
print('train keys', len(train_all), 'pool keys', len(pool))

rows = {}
for tag, prio, path in SRC:
    n = 0
    for m in Chem.ForwardSDMolSupplier(path, sanitize=False):
        if m is None:
            continue
        try:
            Chem.SanitizeMol(m)
            ik = Chem.MolToInchiKey(m).split('-')[0]
            mw = Descriptors.ExactMolWt(m)
        except Exception:
            continue
        if not (100.0 <= mw <= 1300.0):
            continue
        n += 1
        if ik in rows:
            continue
        rows[ik] = dict(ik14=ik, smiles=Chem.MolToSmiles(m), formula=rdMolDescriptors.CalcMolFormula(m),
                        mass=round(mw, 5), cat=tag, prio=prio)
    print(tag, 'kept->', n, 'total unique so far', len(rows))

df = pd.DataFrame(list(rows.values()))
df['in_train'] = df.ik14.isin(train_all).astype('int8')
df['in_pool'] = df.ik14.isin(pool).astype('int8')
pchits = json.load(open(os.path.join(T, 'catalog_pc_hits.json')))
pc = set()
for v in pchits.values():
    pc |= set(v)
df['in_pc'] = df.ik14.isin(pc).astype('int8')
df = df.sort_values(['prio', 'mass']).reset_index(drop=True)
print('rows', len(df), 'in_pubchem', int(df.in_pc.sum()), 'not_in_pubchem', int((df.in_pc == 0).sum()))
print(df.groupby('cat').agg(n=('ik14', 'size'), not_train=('in_train', lambda s: int((s == 0).sum())),
                            not_pool=('in_pool', lambda s: int((s == 0).sum())),
                            not_pc=('in_pc', lambda s: int((s == 0).sum()))))
print('not_pc and not_pool', int(((df.in_pc == 0) & (df.in_pool == 0)).sum()),
      '| not_pc and not_train', int(((df.in_pc == 0) & (df.in_train == 0)).sum()))
os.makedirs(OUT, exist_ok=True)
df[['ik14', 'smiles', 'formula', 'mass', 'cat', 'prio', 'in_train', 'in_pool', 'in_pc']].to_parquet(
    os.path.join(OUT, 'vendor_catalog.parquet'), index=False, compression='zstd')
print('wrote', os.path.getsize(os.path.join(OUT, 'vendor_catalog.parquet')), 'bytes')
