import pandas as pd, os, numpy as np, warnings
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
warnings.filterwarnings('ignore')
RDLogger.DisableLog('rdApp.*')

R = r'C:\Users\adity\Downloads\Enveda'
base = pd.read_csv(os.path.join(R, 'work', 'runlogs', 'p531s_sub', 'baseline_submission.csv'))
truth = pd.read_csv(os.path.join(R, 'work', 'vis_truth.csv'))
tmap = dict(zip(truth.molecule_id, truth.inchikey14))

x = base.smiles.iloc[0]
sep = ';' if ';' in x else ('|' if '|' in x else ' ')
print('sep', repr(sep), 'n parts', len(x.split(sep)))

def key(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    try:
        return inchi.MolToInchiKey(m)[:14]
    except Exception:
        return None

cache = {}
ranks = []
bad = 0
for _, row in base.iterrows():
    tk = tmap.get(row.molecule_id)
    lst = [s for s in str(row.smiles).split(sep) if s]
    rk = 0
    for i, s in enumerate(lst[:25]):
        if s not in cache:
            cache[s] = key(s)
        if cache[s] is None:
            bad += 1
        if tk is not None and cache[s] == tk:
            rk = i + 1
            break
    ranks.append((rk, len(lst)))
print('bad smiles', bad)
mx = max(r[1] for r in ranks)
rr = np.array([r[0] for r in ranks])
lens = np.array([r[1] for r in ranks])
print('list lengths', np.unique(lens, return_counts=True))
mrr = np.where(rr > 0, 1.0 / np.maximum(rr, 1), 0.0)
print('MRR@25 =', mrr.mean())
print('rank1 frac', float((rr == 1).mean()), 'absent', float((rr == 0).mean()))
print('hist', {int(k): int(v) for k, v in zip(*np.unique(rr, return_counts=True))})
np.save(r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\r14q_base_ranks.npy', rr)
