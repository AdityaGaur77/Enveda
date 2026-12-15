"""Prep for big_posiso step 4b: dump the exact candidate lists (rdkit side, py3.14)."""
import os, sys, json
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from big_posiso_enum import move_isomers, canon
ROOT = r'C:\Users\adity\Downloads\Enveda'
HB = os.path.join(ROOT, 'work', 'hardbench')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
D3 = pd.read_json(os.path.join(OUT, 'posiso_stage3.json'))
D3 = D3[D3.reach3].reset_index(drop=True)
B = pd.read_parquet(os.path.join(HB, 'bench_hard.parquet'))
out = {}
for _, r in D3.iterrows():
    g = B[B.mid == r['mid']].reset_index(drop=True)
    ti = int(np.where(g.is_truth.values == 1)[0][0]) if False else int(g.index[g.is_truth.values == 1][0])
    tcan = canon(g.smiles.values[ti])[1]
    listed = {canon(x)[1] for x in g.smiles.values}; listed.discard(None)
    top3 = list(r['top3'])
    iso = set()
    for sm in top3:
        iso |= move_isomers(sm)
    iso = sorted(iso - listed - {tcan})
    sib = [tcan] + iso
    aug = sib + [x for x in top3 if canon(x)[1] != tcan]
    out[r['mid']] = dict(sib=sib, aug=aug, stratum=r['stratum'])
json.dump(out, open(os.path.join(OUT, 'posiso_stage4b_cands.json'), 'w'))
print('molecules', len(out))

# fingerprints for the sanpier kit: identical math to features.structure(..., 2048)[-1]
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
import numpy as np
smis = sorted({s for c in out.values() for s in c['aug']})
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
te = rdMolStandardize.TautomerEnumerator()
fp, ok = [], 0
for s in smis:
    m = Chem.MolFromSmiles(s)
    if m is None:
        fp.append(np.zeros(2048, np.uint8)); continue
    Chem.RemoveStereochemistry(m)
    m = te.Canonicalize(m)
    fp.append(gen.GetFingerprintAsNumPy(m).astype(np.uint8)); ok += 1
X = np.stack(fp)
np.savez_compressed(os.path.join(OUT, 'posiso_stage4b_fp.npz'), smiles=np.array(smis, dtype=object), fp=X)
print('fingerprints', len(smis), 'ok', ok)
