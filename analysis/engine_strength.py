"""Which engine actually ranks the truth first, on the hard stratum? Read the measured rank table."""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np
import pandas as pd

B = r'C:\Users\adity\Downloads\Enveda\work\hardbench\baseline_ranks.parquet'
b = pd.read_parquet(B)
print(b.shape, '| strata', b.stratum.value_counts().to_dict())
print('truth_in_cap', b.truth_in_cap.value_counts().to_dict())
print('n_same_formula', {q: int(np.percentile(b.n_same_formula.dropna(), q)) for q in (25, 50, 75, 90)})

engines = ['nn', 'nn_pop', 'eng', 'rr8', 'pop', 'frag_def', 'rr8_fused', 'nn_ctrl', 'nn_ens', 'ens_pop',
           'rr8_fused_ens']
cap = b[b.truth_in_cap == True]
print(f'\nrows with truth_in_cap: {len(cap)}')
print(f'{"engine":16} {"top1":>6} {"top5":>6} {"top25":>6} {"MRR":>6}   (rank columns, 1 = truth first)')
rows = []
for e in engines:
    r = pd.to_numeric(cap[e], errors='coerce')
    if r.notna().sum() < 10:
        continue
    rr = r.dropna().values
    mrr = float(np.mean(np.where(rr <= 25, 1.0 / rr, 0.0)))
    print(f'{e:16} {(rr == 1).mean():6.3f} {(rr <= 5).mean():6.3f} {(rr <= 25).mean():6.3f} {mrr:6.3f}')
    rows.append((e, float((rr == 1).mean()), mrr))

# how often does the best engine fix what the weakest gets wrong, i.e. is there complementarity at rank 1?
print('\ncomplementarity at rank 1 (truth_in_cap):')
for e in ('nn', 'frag_def', 'eng', 'rr8'):
    if e in cap:
        rr = pd.to_numeric(cap[e], errors='coerce')
        print(f'  {e:10} top1 {float((rr == 1).mean()):.3f}')
both = pd.to_numeric(cap['nn'], errors='coerce').eq(1) & pd.to_numeric(cap['frag_def'], errors='coerce').eq(1)
either = pd.to_numeric(cap['nn'], errors='coerce').eq(1) | pd.to_numeric(cap['frag_def'], errors='coerce').eq(1)
print(f'  nn AND frag both top1: {int(both.sum())} | either: {int(either.sum())} of {len(cap)}')
