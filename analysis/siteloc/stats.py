"""Parent-set facts -> work/siteloc/parent_stats.json: share of parents that are a wrong candidate of the same list,
|delta| < 0.5 share, modcos and Tanimoto-to-truth by parent rank, per stratum. (Diagnostics only; truth used here.)"""
import json

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog('rdApp.*')
OUT = 'C:/Users/adity/Downloads/Enveda/work/siteloc'
HB = 'C:/Users/adity/Downloads/Enveda/work/hardbench'
g = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
R = pd.read_parquet(f'{OUT}/parents.parquet')
M = pd.read_parquet(f'{HB}/bench_hard_mols.parquet').set_index('mid')
C = pd.read_parquet(f'{HB}/bench_hard.parquet', columns=['mid', 'key', 'is_truth'])
ck = C[C.is_truth == 0].groupby('mid').key.apply(set)
R['wrong_cand'] = [k in ck.get(m, set()) for m, k in zip(R.mid, R.pkey)]
R['iso'] = R.delta.abs() < 0.5
fp = lambda s: (lambda m: g.GetFingerprint(m) if m is not None else None)(Chem.MolFromSmiles(s))
tf = {m: fp(s) for m, s in M.truth_smiles_train.items()}
R['tani_truth'] = [DataStructs.TanimotoSimilarity(tf[m], f) if tf[m] is not None and f is not None else np.nan
                   for m, f in zip(R.mid, (fp(s) for s in R.psmiles))]
out = {}
for s, gg in R.groupby('stratum'):
    out[s] = {int(k): dict(n=int(len(x)), wrong_cand=round(float(x.wrong_cand.mean()), 3), iso=round(float(x.iso.mean()), 3),
                           modcos_med=round(float(x.modcos.median()), 3), tani_truth_med=round(float(x.tani_truth.median()), 3),
                           tani_truth_ge07=round(float((x.tani_truth >= 0.7).mean()), 3))
              for k, x in gg.groupby('prank')}
json.dump(out, open(f'{OUT}/parent_stats.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
