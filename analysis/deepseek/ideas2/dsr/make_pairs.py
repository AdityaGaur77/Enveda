"""Build the 234-molecule pair table from the real v69-fair rank_rows.

Populations
  HARD  : truth shipped at rank 2..25, rank-1 row is the impostor   (the an_gold bucket-C residual)
  BASE  : truth at rank 1; rival = best same-formula non-truth at ranks 2..5  (base-rate control)

Writes analysis/deepseek/ideas2/dsr/work/pairs234.parquet
"""
import sys, glob, os
import pandas as pd, numpy as np

sys.stdout.reconfigure(encoding='utf-8')
OUT = 'analysis/deepseek/ideas2/dsr/work'
os.makedirs(OUT, exist_ok=True)

frames = []
for d in sorted(glob.glob('work/out_v69-fair*')):
    f = os.path.join(d, 'rank_rows.parquet')
    if os.path.exists(f):
        frames.append(pd.read_parquet(f)[['mid', 'smiles', 'key', 'formula', 'final_rank', 'is_truth', 'pop']])
df = pd.concat(frames, ignore_index=True)
print('rows', len(df), 'mids', df.mid.nunique())

rows = []
for mid, g in df.groupby('mid'):
    g = g.sort_values('final_rank')
    tr = g[g.is_truth == 1]
    if tr.empty:
        continue
    tr = tr.iloc[0]
    r1 = g.iloc[0]
    if r1.is_truth == 1:
        # base-rate population: rival = best same-formula non-truth in 2..5
        cands = g[(g.final_rank.between(2, 5)) & (g.is_truth == 0) & (g.formula == tr.formula)]
        if cands.empty:
            continue
        rv = cands.iloc[0]
        pop = 'BASE'
    else:
        rv = r1
        pop = 'HARD'
    rows.append(dict(mid=mid, pop=pop, truth_rank=int(tr.final_rank),
                     t_smiles=tr.smiles, t_key=tr.key, i_smiles=rv.smiles, i_key=rv.key,
                     formula=tr.formula, same_formula=int(rv.formula == tr.formula),
                     t_pop=np.nan if pd.isna(tr['pop']) else float(tr['pop']),
                     i_pop=np.nan if pd.isna(rv['pop']) else float(rv['pop'])))

P = pd.DataFrame(rows)
print(P.groupby(['pop', 'same_formula']).size())
P.to_parquet(os.path.join(OUT, 'pairs234.parquet'), index=False)

# how does popularity do on the two populations? (reference row only)
for pop, g in P.groupby('pop'):
    both = g.dropna(subset=['t_pop', 'i_pop'])
    w = (both.t_pop > both.i_pop).sum(); l = (both.t_pop < both.i_pop).sum(); t = len(both) - w - l
    print(f'{pop}: n={len(g)} pop both={len(both)} truth_more_popular={w} less={l} tie={t}')

# how many HARD pairs are same-formula
print('HARD same-formula share', P[P['pop'] == 'HARD'].same_formula.mean())
