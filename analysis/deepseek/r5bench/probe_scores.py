import json, os
import numpy as np
import pandas as pd

R = r'C:\Users\adity\Downloads\Enveda'
B = os.path.join(R, 'work', 'r1bench')

# 1. neural scores structure
p = os.path.join(B, 'scores_neural_best_validation_model_npc.json')
d = json.load(open(p, encoding='utf-8'))
print('== neural scores: type', type(d).__name__, 'len', len(d))
k0 = list(d)[0] if isinstance(d, dict) else None
print('first key:', k0)
v0 = d[k0] if k0 else d[0]
print('value type:', type(v0).__name__)
if isinstance(v0, dict):
    kk = list(v0)[0]
    print('inner key:', kk, '->', v0[kk])
elif isinstance(v0, list):
    print('inner[0]:', v0[0])

# 2. glacier stock structure
p = os.path.join(B, 'scores_glacier_stock_bench_npc.json')
g = json.load(open(p, encoding='utf-8'))
print('== glacier stock: type', type(g).__name__, 'len', len(g))
k0 = list(g)[0]
v0 = g[k0]
print('first key:', k0, 'value type:', type(v0).__name__)
if isinstance(v0, dict):
    kk = list(v0)[0]
    print('inner:', kk, '->', v0[kk])
n_cov = sum(1 for v in g.values() if isinstance(v, dict) and any(x is not None for x in v.values()))
print('GL-covered mols:', n_cov, '/', len(g))

# 3. min_cid
p = os.path.join(B, 'min_cid.json')
if os.path.isfile(p):
    mc = json.load(open(p, encoding='utf-8'))
    print('== min_cid: type', type(mc).__name__, 'len', len(mc))
    if isinstance(mc, dict):
        k0 = list(mc)[0]
        print('first:', k0, '->', mc[k0])

# 4. v69-fair judge
for k in (0, 1, 2):
    pdir = os.path.join(R, 'work', f'out_v69-fair{k}')
    files = os.listdir(pdir)
    print(f'== v69-fair{k} files:', sorted(files))
    rr = pd.read_parquet(os.path.join(pdir, 'rank_rows.parquet'))
    print('rank_rows cols:', list(rr.columns), 'rows:', len(rr))
    print(rr.head(3).to_string())
    st = pd.read_csv(os.path.join(pdir, 'sim_truth.csv'))
    print('sim_truth cols:', list(st.columns), 'rows:', len(st))
    break
