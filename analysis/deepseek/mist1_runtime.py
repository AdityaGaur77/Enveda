"""Time the MIST scoring at inference (the run-time question for mist1).

Same path as analysis/frigid/mist_rerank.py and kaggle/p492-mist/cell_mist_rerank.py: fine-tuned ScaledMIST from
mist_ft_best.pt, feat.featurize per (candidate formula, spectrum), up to 8 positive spectra per molecule.
Times N molecules from the hardbench tims list and reports seconds per molecule and forward passes per molecule.
"""
import json
import os
import sys
import time

import numpy as np
import pandas as pd

ROOT = r'C:\Users\adity\Downloads\Enveda'
sys.path.insert(0, os.path.join(ROOT, 'analysis', 'frigid'))
import eval_ft as E  # noqa: E402

N = 8
out = {}
model = E.load(f'{ROOT}/work/mist_ft_out/mist_ft_best.pt')
try:
    import torch
    out['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
except Exception:
    out['device'] = 'unknown'

B = pd.read_parquet(f'{ROOT}/work/siteloc/baseline.parquet', columns=['mid', 'pid', 'A', 'is_truth', 'stratum'])
H = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard.parquet', columns=['mid', 'pid', 'smiles'])
B = B.merge(H, on=['mid', 'pid'], how='left')
S = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_spectra.parquet')
S = S[S.adduct.isin(set(E.F.ADDUCT))]
Sg = {m: g.head(8) for m, g in S.groupby('mid')}

tims = B[B.stratum == 'tims'].sort_values(['mid', 'A'], ascending=[True, False])
mids = [m for m, g in tims.groupby('mid', sort=False) if m in Sg][:N]
rows, nf, total = [], [], []
for mid in mids:
    g = tims[tims.mid == mid].head(25)
    specs = list(Sg[mid].itertuples())
    formulas = []
    for s in g.smiles:
        from rdkit import Chem
        from rdkit.Chem import rdMolDescriptors
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is not None:
            f = rdMolDescriptors.CalcMolFormula(m)
            if f not in formulas:
                formulas.append(f)
    t0 = time.perf_counter()
    for f in formulas:
        E.predict(model, f, specs, 20)
    dt = time.perf_counter() - t0
    rows.append(dict(mid=str(mid), n_candidates=len(g), n_formulas=len(formulas), seconds=round(dt, 2),
                     s_per_formula=round(dt / max(1, len(formulas)), 3)))
    total.append(dt)
    nf.append(len(formulas))

out['molecules'] = rows
out['seconds_per_molecule'] = round(float(np.mean(total)), 1)
out['formulas_per_molecule'] = round(float(np.mean(nf)), 1)
out['projection_400'] = dict(minutes_cpu=round(float(np.mean(total)) * 400 / 60, 1),
                             candidates_scored=int(np.mean(nf) * 400))
print(json.dumps(out, indent=1))
json.dump(out, open(f'{ROOT}/analysis/deepseek/mist1_runtime.json', 'w'), indent=1)
