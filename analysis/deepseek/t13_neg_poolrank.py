"""T13_NEG step 4: where the truth sits in the full r5 pool for neg-only lists + a matched jitter null.

Also checks whether the one analog-capable neg-only list (PSIRYXWQEOZQRA) has its truth among the
generated analog candidates.
"""
import json, sys
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

R = Path(r'C:/Users/adity/Downloads/Enveda')
W = R / 'analysis/deepseek/work'
sys.path.insert(0, str(R / 'analysis/deepseek'))
sys.path.insert(0, str(R / 'analysis/deepseek/p524_kaggle_out/analog_src'))
import n1_leakfree as n
import analog_core as ac

c41 = n.load_c41()
Qs, spectra = n.load_lists(c41, 'san')
n.prepare_votes(Qs, c41)
Qp, _ = n.load_lists(c41, 'nnpop')
n.prepare_votes(Qp, c41)
NEG = sorted(qk for qk, g in spectra.items()
             if all(str(p).strip().lower()[:1] in ('n', '-') for p in g.pol.astype(str)))
print('neg-only', len(NEG))

# full-pool rank of the truth under both base orders
rows = {str(r['qk']): r for r in pd.read_pickle(W / 'r5_scores_300.pkl')['rows']}
rows.update({str(r['qk']): r for r in pd.read_pickle(W / 'r5_scores_1000.pkl')['rows']})
clean = pd.read_parquet(W / 'r5_clean150.parquet')
truth = dict(zip(clean.key.astype(str), clean.truth_skey.astype(str)))
pop_df = pd.read_parquet(W / 'r5_pool_cands2_all.parquet', columns=['qk', 'skey', 'pop'])
pop = {(str(a), str(b)): float(c) for a, b, c in zip(pop_df.qk, pop_df.skey, pop_df['pop'])}

def z(v):
    v = np.asarray(v, float)
    m, s = np.nanmean(v), np.nanstd(v)
    return np.nan_to_num((v - m) / s) if s > 0 else np.zeros(len(v))

print('\nqk               npool truth_poolrank_san truth_poolrank_nnpop  t25_san t25_nnpop')
for qk in NEG:
    r = rows[qk]
    tk = truth[qk]
    keys = [str(k) for k in r['keys']]
    nn = sum(n.LAM[m] * z(r[m]) for m in n.MODELS)
    pv = np.array([pop.get((qk, k), np.nan) for k in keys], float)
    pv = np.where(np.isfinite(pv), pv, np.nanmin(pv) if np.isfinite(pv).any() else 0.0)
    o_san = np.argsort(-z(r['san']), kind='stable')
    o_nn = np.argsort(-(nn + 0.25 * z(pv)), kind='stable')
    pr_san = int(np.where(o_san == keys.index(tk))[0][0]) + 1 if tk in keys else 0
    pr_nn = int(np.where(o_nn == keys.index(tk))[0][0]) + 1 if tk in keys else 0
    t25s = pr_san if pr_san <= 25 else 0
    t25n = pr_nn if pr_nn <= 25 else 0
    print(f'{qk} {len(keys):6d} {pr_san:8d} {pr_nn:12d} {t25s:9d} {t25n:9d}')

# is the PSIRYXWQEOZQRA truth among the generated analog candidates?
an = json.loads((W / 't13_neg_analog.json').read_text())
qk = 'PSIRYXWQEOZQRA'
formula, metric = c41['_c2_chem']()
cand = an[qk]
mk = [metric(s) for s in cand['smiles']]
tk = truth[qk]
print('\nanalog candidates for', qk, 'n', len(cand['smiles']), 'truth', tk, 'in_cands', tk in mk,
      'pred range', (min(cand['pred']), max(cand['pred'])) if cand['pred'] else None)
if tk in mk:
    i = mk.index(tk)
    print(' truth analog pred rank', i + 1, 'pred', cand['pred'][i], 'path min_rank', cand['min_rank'][i])
print('truth rank in top25 (san/nnpop):',
      [d['t'] for d in Qs if d['qk'] == qk], [d['t'] for d in Qp if d['qk'] == qk])
