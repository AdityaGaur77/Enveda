"""big_posiso step 3 run: truth-deletion + positional-isomer enumeration of the rank-1 / top-3."""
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
S12 = json.load(open(os.path.join(OUT, 'posiso_stage12_rows.json')))

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
t0 = time.time()
recs = []
done = 0
for rec in S12:
    if not rec['in_cap']:
        continue
    if N and done >= N:
        break
    done += 1
    gg = B[B.mid == rec['mid']].reset_index(drop=True)
    s = np.column_stack([z(gg[c].values) for c in ('rr8', 'pop', 'nn_ctrl', 'frag_def')]).sum(1)
    ti = int(np.where(gg.is_truth.values == 1)[0][0])
    tcan = canon(gg.smiles.values[ti])[1]
    keep = np.arange(len(gg)) != ti
    cand = gg[keep].reset_index(drop=True).iloc[np.argsort(-s[keep], kind='stable')]
    top = list(cand.smiles.values[:3])
    if not top:
        continue
    listed = set()
    for sm in gg.smiles.values:
        c = canon(sm)[1]
        if c: listed.add(c)
    u1 = move_isomers(top[0])
    u3 = set(u1)
    for sm in top[1:]:
        u3 |= move_isomers(sm)
    new1 = u1 - listed
    new3 = u3 - listed
    recs.append(dict(mid=rec['mid'], stratum=rec['stratum'], fusrank=rec['fusrank'],
                     pos_top3=rec['pos_top3'], pos_top1=rec['pos_top1'],
                     reach1=bool(tcan in u1), reach3=bool(tcan in u3),
                     decoys1=len(new1), decoys3=len(new3)))
print('mols', len(recs), f'{time.time()-t0:.0f}s')
D = pd.DataFrame(recs)
print(D.groupby('stratum').agg(n=('mid', 'size'), reach1=('reach1', 'mean'), reach3=('reach3', 'mean'),
                               d1=('decoys1', 'median'), d3=('decoys3', 'median')).round(3).to_string())
print('ALL reach1', round(D.reach1.mean(), 4), 'reach3', round(D.reach3.mean(), 4),
      'median decoys top1/top3', D.decoys1.median(), D.decoys3.median())
sub = D[D.fusrank > 25]
if len(sub):
    print('cut-pop n', len(sub), 'reach3', round(sub.reach3.mean(), 4), 'decoys3 med', sub.decoys3.median())
print('pos_top3 flag agreement: reach3 & pos_top3', int((D.reach3 & D.pos_top3).sum()),
      '| reach3 only', int((D.reach3 & ~D.pos_top3).sum()), '| pos only', int((~D.reach3 & D.pos_top3).sum()))
D.to_json(os.path.join(OUT, 'posiso_stage3.json'), orient='records')
