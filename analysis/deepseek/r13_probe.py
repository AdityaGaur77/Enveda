"""R13 probe 2: v69-fair rank_rows availability, key match, lib_max; quick bucket counts."""
from pathlib import Path
import pickle
import numpy as np, pandas as pd

ROOT = Path('.')
W = ROOT / 'analysis/deepseek/work'

# does the fair-sim rank_rows exist (lib_max source)?
for k in range(3):
    p = ROOT / f'work/out_v69-fair{k}/rank_rows.parquet'
    print(p, p.exists())

try:
    rk = pd.concat([pd.read_parquet(ROOT / f'work/out_v69-fair{k}/rank_rows.parquet').assign(shard=k) for k in range(3)])
    print('rank_rows cols:', rk.columns.tolist())
    print('n', len(rk), 'mids', rk.mid.nunique(), 'keys', rk.key.nunique())
    q = pd.read_parquet(W / 'web1208_v69_q.parquet')
    keys = set(rk.key.astype(str))
    print('q keys in rank_rows keys:', sum(kk in keys for kk in q.key), '/', len(q))
    m = rk[rk.key.isin(set(q.key))]
    print('lib_max per key unique?', m.groupby('key').lib_max.nunique().max())
    print('lib_max stats on matched:', m.groupby('key').lib_max.max().describe())
    print('lib_max >= 0.825 count:', (m.groupby('key').lib_max.max() >= 0.825).sum())
    print('src values:', m.groupby('key').src.first().value_counts().to_dict())
except Exception as e:
    print('rank_rows ERR', repr(e))

# quick bucket counts on the bench
c = pd.read_parquet(W / 'web1208_v69_cands.parquet')
q = pd.read_parquet(W / 'web1208_v69_q.parquet')
S = pickle.load(open(W / 'web1208_v69_scores.pkl', 'rb'))['rows']
P = pickle.load(open(W / 'web1208_np_scores.pkl', 'rb'))['rows']

tr = c[c.is_truth == 1].set_index('qk')
print('truth rows', len(tr), 'unique', tr.index.nunique())
print('truth skey == qk for all:', (tr.skey == tr.index).all())

pos = {}
for qk, g in c.groupby('qk'):
    g = g.sort_values('final_rank')
    t = g[g.is_truth == 1]
    pos[qk] = int(t.final_rank.iloc[0]) if len(t) else 0
ps = pd.Series(pos)
print('rank dist:', ps.value_counts().sort_index().head(30).to_dict())
print('rank1', (ps == 1).sum(), 'r2-5', ps.between(2, 5).sum(), 'r6-25', ps.between(6, 25).sum(), 'absent', (ps == 0).sum())

# scores alignment: scores keys == cands final_rank order?
mism = 0
for x in S:
    g = c[c.qk == x['qk']].sort_values('final_rank')
    if [str(k) for k in x['keys']] != [str(k) for k in g.skey]:
        mism += 1
print('score-order mismatches:', mism, '/', len(S))

# truth in COCONUT pool?
inpool = {}
for x in P:
    inpool[x['qk']] = x['qk'] in set(str(k) for k in x['keys'])
ip = pd.Series(inpool)
print('truth in own COCONUT pool:', ip.sum(), '/', len(ip), ' (v69 subset:', ip[[k for k in pos if k in ip.index]].sum(), '/', len(pos), ')')

# absent truths: leader formula vs truth formula
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as rmd
RDLogger.DisableLog('rdApp.*')
lead = c[c.final_rank == 1].set_index('qk')
absent = [k for k in pos if pos[k] == 0]
print('absent n', len(absent))
for k in absent:
    lf = rmd.CalcMolFormula(Chem.MolFromSmiles(lead.loc[k, 'smiles']))
    print(' ', k, 'truth', q.set_index('key').formula[k], 'leader', lf, 'inpool', bool(ip.get(k, False)))
