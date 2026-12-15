import pandas as pd, os, numpy as np
from rdkit import Chem
from rdkit.Chem import inchi
import warnings
warnings.filterwarnings('ignore')
from rdkit import RDLogger
RDLogger.DisableLog('rdApp.*')

R = r'C:\Users\adity\Downloads\Enveda'
base = pd.read_csv(os.path.join(R, 'work', 'runlogs', 'p531s_sub', 'baseline_submission.csv'))
truth = pd.read_csv(os.path.join(R, 'work', 'vis_truth.csv'))
tmap = dict(zip(truth.molecule_id, truth.inchikey14))

cache = {}
def key(s):
    if s not in cache:
        m = Chem.MolFromSmiles(s)
        cache[s] = inchi.MolToInchiKey(m)[:14] if m is not None else None
    return cache[s]

ranks = []
for _, row in base.iterrows():
    tk = tmap[row.molecule_id]
    lst = str(row.smiles).split(';')
    rk = 0
    for i, s in enumerate(lst[:25]):
        if key(s) == tk:
            rk = i + 1
            break
    ranks.append(rk)
ranks = np.array(ranks)
mrr = np.where(ranks > 0, 1.0 / np.maximum(ranks, 1), 0.0)
print('n lists', len(ranks), 'list len', len(str(base.smiles.iloc[0]).split(';')))
print('MRR@25 =', mrr.mean())
print('rank1', float((ranks == 1).mean()), 'absent', float((ranks == 0).mean()))
print('hist', {int(k): int(v) for k, v in zip(*np.unique(ranks, return_counts=True))})
print('first 20 ranks', ranks[:20].tolist())
