"""Step 4b: Morgan r2 2048-bit Tanimoto of each retrieved parent to the unit's truth -> analog_cands.parquet column tani.

work/fiora_venv/Scripts/python.exe -I -X utf8 analysis/xinst/analog_tani.py
"""
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
W = 'C:/Users/adity/Downloads/Enveda/work/xinst'
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
fp = {}


def get(s):
    if s not in fp:
        m = Chem.MolFromSmiles(str(s))
        fp[s] = gen.GetFingerprint(m) if m is not None else None
    return fp[s]


A = pd.read_parquet(f'{W}/analog_cands.parquet')
t = []
for a, b in zip(A.tsmiles, A.psmiles):
    x, y = get(a), get(b)
    t.append(DataStructs.TanimotoSimilarity(x, y) if x is not None and y is not None else 0.0)
A['tani'] = t
A.to_parquet(f'{W}/analog_cands.parquet', index=False)
print(len(A), A.tani.describe())
