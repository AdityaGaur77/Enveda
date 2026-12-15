import sys, io, os, pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
R = r'C:\Users\adity\Downloads\Enveda'
tr = pd.read_parquet(R + r'\work\validation_intel\visible_test_truth.parquet')
sub = pd.read_csv(R + r'\work\out_base_v29\submission.csv', dtype=str, keep_default_na=False)
m = dict(zip(sub.molecule_id, sub.smiles))
t = tr.groupby('molecule_id')['inchikey14'].agg(lambda s: sorted(set(map(str, s))))
print('n truth mols', len(t))
for mid in list(t.index)[:5]:
    w = t[mid]
    smis = m.get(mid, '').split(';')[:5]
    print(mid, 'want', w)
    for s in smis:
        mm = Chem.MolFromSmiles(s)
        k = Chem.MolToInchiKey(mm).split('-')[0] if mm else 'PARSEFAIL'
        print('    ', k, s[:60])
