import sys
from pathlib import Path
R = Path(r'C:/Users/adity/Downloads/Enveda')
sys.path.insert(0, str(R / 'analysis/deepseek'))
import n1_leakfree as n
import t13_neg_price as tp
c41 = n.load_c41()
Qs, _ = n.load_lists(c41, 'san')
Qp, _ = n.load_lists(c41, 'nnpop')
ds = {d['qk']: d for d in Qs}
dp = {d['qk']: d for d in Qp}
print('qk                  h  t_san  t_nnpop  n_san  n_nnpop')
for q in tp.NEG:
    print(f'{q}  {ds[q]["h"]}   {ds[q]["t"]:5d}  {dp[q]["t"]:6d}  {len(ds[q]["S"]):4d}  {len(dp[q]["S"]):5d}')
print('\nhalf0:', [(q, ds[q]['t']) for q in tp.NEG if ds[q]['h'] == 0])
print('half1 truths:', [(q, ds[q]['t'], dp[q]['t']) for q in tp.NEG if ds[q]['h'] == 1 and ds[q]['t']])
