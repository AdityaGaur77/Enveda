"""Cheap prefilters on R8_TIMS capped-2000 pools (truth inserted): truth rank by popularity prior, NP score, random."""
import sys, os, numpy as np, pandas as pd
from rdkit import Chem, RDLogger; from rdkit.Chem import RDConfig; RDLogger.DisableLog('rdApp.*')
sys.path.append(os.path.join(RDConfig.RDContribDir, 'NP_Score')); import npscorer
fs = npscorer.readNPModel()
W = 'C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/'
d = pd.read_parquet(W + 'r5_pool_cands_tims.parquet')
rng = np.random.default_rng(0); out = []
for qk, g in d.groupby('qk'):
    g = g.reset_index(drop=True)
    if qk not in set(g.ck): continue
    t = int(np.flatnonzero(g.ck.values == qk)[0])
    np_s = np.array([(lambda m: npscorer.scoreMol(m, fs) if m else -9)(Chem.MolFromSmiles(s)) for s in g.smiles])
    def rk(v): return 1 + (v > v[t]).sum()
    out.append(dict(qk=qk, n=len(g), pop=rk(g['pop'].fillna(-9).values), npl=rk(np_s), rand=rk(rng.random(len(g))), truth_src=g.src[t]))
r = pd.DataFrame(out); r.to_csv(W + 'r9_tims_prefilter.csv', index=False)
print(len(r), 'pool median', r.n.median(), r.truth_src.value_counts().to_dict())
for a in ['pop', 'npl', 'rand']:
    print(a, 'median', r[a].median(), ' '.join(f'top{k}:{(r[a]<=k).mean():.2f}' for k in (100, 300, 600, 1000)))
