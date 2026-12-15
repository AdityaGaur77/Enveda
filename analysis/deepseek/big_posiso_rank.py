"""Part 1-2 of big_posiso: on the leak-free hardbench, among molecules whose truth the deployed-strength
ranker would CUT (rank > 25), what is the truth's relation to the list members, and is it a positional
isomer of the rank-1 / top-3 candidates?

Population: work/hardbench (sanpier validation split NP + timsTOF stratum), truth always present in the
pool window; `is_truth` marks it. Leak status: no model is trained here; the truth structure is used only
to evaluate. Candidate SMILES / spectra are the bench's own.
"""
import os, json, sys, time
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors, DataStructs
from rdkit.Chem.Scaffolds import MurckoScaffold
RDLogger.DisableLog('rdApp.*')

ROOT = r'C:\Users\adity\Downloads\Enveda'
HB = os.path.join(ROOT, 'work', 'hardbench')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')

B = pd.read_parquet(os.path.join(HB, 'bench_hard.parquet'))
R = pd.read_parquet(os.path.join(HB, 'baseline_ranks.parquet'))

_c = {}
def M(s):
    if s not in _c:
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is None:
            _c[s] = None
        else:
            m2 = Chem.Mol(m); Chem.RemoveStereochemistry(m2)
            _c[s] = dict(
                mol=m2,
                can=Chem.MolToSmiles(m2),
                formula=rdMolDescriptors.CalcMolFormula(m2),
                scaf=MurckoScaffold.MurckoScaffoldSmiles(mol=m2, includeChirality=False),
                fp=rdMolDescriptors.GetMorganFingerprintAsBitVect(m2, 2, nBits=2048),
                env1=dict(rdMolDescriptors.GetMorganFingerprint(m2, 1, useCounts=True, useChirality=False).GetNonzeroElements()),
                env2=dict(rdMolDescriptors.GetMorganFingerprint(m2, 2, useCounts=True, useChirality=False).GetNonzeroElements()),
                nat=m2.GetNumAtoms(),
            )
    return _c[s]

def z(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    if ok.sum() < 2: return np.zeros_like(v)
    sd = v[ok].std(ddof=1)
    o = (v - v[ok].mean()) / sd if sd > 0 else np.zeros_like(v)
    o[~ok] = 0.0
    return o

t0 = time.time()
rows = []
for mid, g in B.groupby('mid', sort=False):
    s = np.column_stack([z(g[c].values) for c in ('rr8', 'pop', 'nn_ctrl', 'frag_def')]).sum(1)
    order = np.argsort(-s, kind='stable')
    rank = int(np.where(order == np.where(g.is_truth.values == 1)[0][0])[0][0]) + 1
    rows.append((mid, rank))
    if len(rows) % 400 == 0:
        print('ranked', len(rows), f'{time.time()-t0:.0f}s', flush=True)
F = pd.DataFrame(rows, columns=['mid', 'fusrank'])
F = F.merge(R[['mid', 'stratum', 'truth_in_cap', 'n_window', 'truth_win_rank', 'rival_same_formula']], on='mid')
print('fusion MRR', float(np.mean(1 / F.fusrank)))
print('fusion top1', float((F.fusrank <= 1).mean()), 'top3', float((F.fusrank <= 3).mean()),
      '<=25', float((F.fusrank <= 25).mean()))
print('by stratum <=25', F.groupby('stratum').apply(lambda d: float((d.fusrank <= 25).mean())).to_dict())
F.to_parquet(os.path.join(OUT, 'posiso_fusrank.parquet'), index=False)
print('saved', time.time() - t0)
