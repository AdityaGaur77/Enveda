"""big_posiso step 3 (full): truth-deletion + positional-isomer enumeration, both class-3 regimes.

  in_cap  : truth in the scored cap -> delete the truth row, enumerate the top-1/top-3 of what remains
            (the "if the truth were missing" intervention)
  out_cap : truth in the +/-10 ppm window but NOT in the scored cap -> the truth is already absent from
            the list the pipeline would submit; enumerate the top-1/top-3 of that list
Leak-free (sanpier validation split NP + timsTOF); truth used only to score reach.
"""
import os, json, sys, time
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from big_posiso_enum import move_isomers, canon, z
RDLogger.DisableLog('rdApp.*')
ROOT = r'C:\Users\adity\Downloads\Enveda'
HB = os.path.join(ROOT, 'work', 'hardbench')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
B = pd.read_parquet(os.path.join(HB, 'bench_hard.parquet'))
RK = pd.read_parquet(os.path.join(OUT, 'posiso_fusrank.parquet')).set_index('mid')
N = int(sys.argv[1]) if len(sys.argv) > 1 else 0

t0 = time.time()
recs = []
for k, (mid, gg) in enumerate(B.groupby('mid', sort=False)):
    if N and k >= N:
        break
    g = gg.reset_index(drop=True)
    s = np.column_stack([z(g[c].values) for c in ('rr8', 'pop', 'nn_ctrl', 'frag_def')]).sum(1)
    ti = int(np.where(g.is_truth.values == 1)[0][0])
    tcan = canon(g.smiles.values[ti])[1]
    in_cap = bool(RK.loc[mid, 'truth_in_cap'])
    if in_cap:
        keep = np.arange(len(g)) != ti
        cand = g[keep].reset_index(drop=True).iloc[np.argsort(-s[keep], kind='stable')]
    else:
        cand = g.iloc[np.argsort(-s, kind='stable')].reset_index(drop=True)
    top = list(cand.smiles.values[:3])
    if not tcan or not top:
        continue
    listed = {canon(x)[1] for x in g.smiles.values}
    listed.discard(None)
    u1 = move_isomers(top[0])
    u3 = set(u1)
    for sm in top[1:]:
        u3 |= move_isomers(sm)
    recs.append(dict(mid=mid, stratum=str(RK.loc[mid, 'stratum']), in_cap=in_cap,
                     fusrank=int(RK.loc[mid, 'fusrank']),
                     reach1=bool(tcan in u1), reach3=bool(tcan in u3),
                     reach2=bool(tcan in u1 or tcan in move_isomers(top[1]) if len(top) > 1 else False),
                     decoys1=len(u1 - listed), decoys3=len(u3 - listed),
                     truth=tcan, top1=top[0], top3=top))
    if (k + 1) % 500 == 0:
        print('done', k + 1, f'{time.time()-t0:.0f}s', flush=True)
print('mols', len(recs), f'{time.time()-t0:.0f}s')
D = pd.DataFrame(recs)
for tag, sub in [('ALL', D), ('in_cap', D[D.in_cap]), ('out_cap', D[~D.in_cap])]:
    print(tag, 'n', len(sub), '| reach1', round(100 * sub.reach1.mean(), 2) if len(sub) else None,
          'reach2', round(100 * sub.reach2.mean(), 2) if len(sub) else None,
          'reach3', round(100 * sub.reach3.mean(), 2) if len(sub) else None,
          '| decoys1 med', sub.decoys1.median(), 'decoys3 med', sub.decoys3.median())
for st in ('np', 'tims'):
    sub = D[(D.stratum == st)]
    print(st, 'n', len(sub), 'reach3', round(100 * sub.reach3.mean(), 2),
          '| out_cap n', int((~sub.in_cap).sum()),
          'out_cap reach3', round(100 * sub[~sub.in_cap].reach3.mean(), 2) if (~sub.in_cap).any() else None)
D.to_json(os.path.join(OUT, 'posiso_stage3.json'), orient='records')
print('saved')
