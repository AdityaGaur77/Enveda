"""big_posiso step 2 summary: relation class of the truth vs the best same-formula list member."""
import os, json
import numpy as np
import pandas as pd
ROOT = r'C:\Users\adity\Downloads\Enveda'
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
S12 = pd.read_json(os.path.join(OUT, 'posiso_stage12_rows.json'))
S3 = pd.read_json(os.path.join(OUT, 'posiso_stage3.json'))
S12 = S12.merge(S3[['mid', 'reach1', 'reach3', 'decoys3']], on='mid', how='left')

def cls(r):
    b = r['best_all']
    if not isinstance(b, dict):
        return 'no_same_formula'
    if b.get('ident'):
        return 'identical'
    if b.get('seq') and (b.get('side') or b.get('e1')):
        return 'positional'
    if b.get('seq'):
        return 'same_scaffold_other_substituents'
    return 'scaffold_change'

S12['rel'] = S12.apply(cls, axis=1)
def table(sub, name):
    if not len(sub):
        return
    vc = sub.rel.value_counts(normalize=True).mul(100).round(1).to_dict()
    print(f'{name:34s} n={len(sub):5d} ' + '  '.join(f'{k}={v}' for k, v in vc.items()) +
          f'  | maxT med={sub.max_tt_same.median():.2f}  reach3={100*sub.reach3.fillna(0).mean():.1f}%')

table(S12, 'all hardbench')
table(S12[S12.stratum == 'np'], 'np')
table(S12[S12.stratum == 'tims'], 'tims')
table(S12[S12.fusrank > 25], 'truth cut by scorer')
table(S12[~S12.in_cap], 'truth out of cap (class 3)')
table(S12[(~S12.in_cap) & (S12.stratum == 'tims')], 'tims out of cap')
# Tanimoto band of the best same-formula member
for lo, hi in [(0.9, 1.01), (0.7, 0.9), (0.5, 0.7), (0.3, 0.5), (0.0, 0.3)]:
    sub = S12[(S12.max_tt_same >= lo) & (S12.max_tt_same < hi)]
    print(f'maxT [{lo},{hi}) n={len(sub):5d} positional={100*sub.rel.eq("positional").mean():.1f}% reach3={100*sub.reach3.fillna(0).mean():.1f}%')
print()
print('top-3 positional flag vs enumerator reach (all hardbench):')
print(pd.crosstab(S12.pos_top3.astype(bool), S12.reach3.fillna(False)))
json.dump(dict(rel_all=S12.rel.value_counts(normalize=True).to_dict(),
               rel_incap=S12[~S12.in_cap].rel.value_counts(normalize=True).to_dict(),
               rel_tims=S12[S12.stratum == 'tims'].rel.value_counts(normalize=True).to_dict()),
          open(os.path.join(OUT, 'posiso_stage2.json'), 'w'), indent=2)
