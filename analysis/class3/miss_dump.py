"""Class-3 misses (2026-10-26): for each bench truth missing from PubChem, its nearest OTHER training structure
(oracle analog), the formula change, and whether derive() (+ the 2 chain CH2 rules) reaches it. Writes
work/class3/misses.csv for rule design.

python analysis/class3/miss_dump.py
"""
import os
import sys

import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

sys.path.insert(0, os.path.dirname(__file__))
import gen_reach as G  # noqa: E402


def fdiff(a, b):
    from collections import Counter
    import re
    ca = Counter({e: int(n or 1) for e, n in re.findall(r'([A-Z][a-z]?)(\d*)', a)})
    cb = Counter({e: int(n or 1) for e, n in re.findall(r'([A-Z][a-z]?)(\d*)', b)})
    d = {e: cb[e] - ca[e] for e in set(ca) | set(cb) if cb[e] != ca[e]}
    return ' '.join(f'{e}{v:+d}' for e, v in sorted(d.items())) or '0'


def main():
    import json
    import numpy as np
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Descriptors import ExactMolWt
    b = json.load(open(f'{G.ROOT}/work/isobench/bench.json'))
    miss = [m for m in b if not np.isfinite(next(c['pop'] for c in m['cands'] if c['truth']))]
    st = pd.read_parquet(f'{G.ROOT}/work/cache/train_structs.parquet', columns=['inchikey14', 'smiles'])
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    mols = [(k, s, Chem.MolFromSmiles(s)) for k, s in zip(st.inchikey14, st.smiles)]
    mols = [x for x in mols if x[2] is not None]
    fps = [gen.GetFingerprint(x[2]) for x in mols]; keys = np.array([x[0] for x in mols])
    for k, v in G.EXTRA.items():
        G.D._TRANSFORMS[k] = v
    G.D._COMBOS = None; G.D._RXN.clear()
    rows = []
    for m in miss:
        mt = Chem.MolFromSmiles(m['truth_smiles'])
        sims = np.array(DataStructs.BulkTanimotoSimilarity(gen.GetFingerprint(mt), fps)); sims[keys == m['key']] = -1
        j = int(np.argmax(sims)); rs = mols[j][1]
        delta = ExactMolWt(mt) - ExactMolWt(mols[j][2])
        hit, n = G.reach(rs, m['key'], delta)
        rows.append(dict(mid=m['mid'], lib=m['lib'], sim=round(float(sims[j]), 2), hit=hit, n=n,
                         dform=fdiff(CalcMolFormula(mols[j][2]), CalcMolFormula(mt)), delta=round(delta, 4),
                         parent=rs, truth=m['truth_smiles']))
    os.makedirs(f'{G.ROOT}/work/class3', exist_ok=True)
    df = pd.DataFrame(rows); df.to_csv(f'{G.ROOT}/work/class3/misses.csv', index=False)
    print('reach', df.hit.mean().round(2), df.hit.sum(), '/', len(df))
    print(df[~df.hit].dform.value_counts().to_string())


if __name__ == '__main__':
    main()
