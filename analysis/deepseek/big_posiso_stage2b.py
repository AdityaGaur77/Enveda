import os, json
import numpy as np, pandas as pd
OUT = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
S12 = pd.read_json(os.path.join(OUT, 'posiso_stage12_rows.json'))
S3 = pd.read_json(os.path.join(OUT, 'posiso_stage3.json'))
S12 = S12.merge(S3[['mid', 'reach1', 'reach3', 'decoys3']], on='mid', how='left')

def cls(b):
    if not isinstance(b, dict):
        return 'no_same_formula_top3'
    if b.get('ident'):
        return 'identical'
    if b.get('seq') and (b.get('side') or b.get('e1')):
        return 'positional'
    if b.get('seq'):
        return 'same_scaffold_other_subst'
    return 'scaffold_change'

for tag in ('best_top1', 'best_top3', 'best_all'):
    S12['rel_' + tag] = S12[tag].apply(cls)
def table(sub, name):
    vc = sub.rel_best_top3.value_counts(normalize=True).mul(100).round(1).to_dict()
    print(f'{name:30s} n={len(sub):5d} top3-rel: ' + '  '.join(f'{k}={v}' for k, v in vc.items())
          + f'  | reach3={100*sub.reach3.fillna(0).mean():.1f}%')
table(S12, 'all')
table(S12[S12.stratum == 'np'], 'np')
table(S12[S12.stratum == 'tims'], 'tims')
table(S12[~S12.in_cap], 'truth absent from list')
print()
# positional in top3 vs reach
print(pd.crosstab(S12.rel_best_top3.eq('positional'), S12.reach3.fillna(False)))
# among positional-in-top3, how many single move
pos = S12[S12.rel_best_top3.eq('positional')]
print('positional(top3) n', len(pos), 'single-move reach', round(100 * pos.reach3.fillna(0).mean(), 1))
print('reach3 within np positional', round(100 * pos[pos.stratum == 'np'].reach3.fillna(0).mean(), 1))
print('reach3 within tims positional', round(100 * pos[pos.stratum == 'tims'].reach3.fillna(0).mean(), 1))
