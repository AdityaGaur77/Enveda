import hashlib
import numpy as np, pandas as pd

R = 'work'
def half(m): return int(hashlib.md5(str(m).encode()).hexdigest(), 16) % 2
rks = pd.concat([pd.read_parquet(f'{R}/out_v69-fair{k}/rank_rows.parquet') for k in range(3)], ignore_index=True)
e1 = pd.concat([pd.read_parquet(f'{R}/out_v69-fair{k}/eng1_rows.parquet') for k in range(3)], ignore_index=True)
e1 = e1.drop_duplicates(['mid', 'key'], keep='first')
pid = {(m, k): p for m, k, p in zip(e1.mid, e1.key, e1.pid)}
pop = {(m, k): p for m, k, p in zip(e1.mid, e1.key, e1['pop'])}
iso = set(pd.read_csv('analysis/deepseek/work/iso75_final.csv').mid.astype(str))

rows = []
for mid, g in rks.groupby('mid'):
    tr = g[g.is_truth == 1].sort_values('final_rank')
    r1 = g[g.final_rank == 1]
    r2 = g[g.final_rank == 2]
    if tr.empty or r1.empty: continue
    tk = tr.iloc[0].key; trank = int(tr.iloc[0].final_rank)
    if mid in iso and trank > 1:
        kind = 'hard'; ik = r1.iloc[0].key
    elif trank == 1 and not r2.empty:
        kind = 'correct'; ik = r2.iloc[0].key
    else:
        continue
    rows.append(dict(mid=mid, kind=kind, half=half(mid),
                     pt=pid.get((mid, tk), -99), pi=pid.get((mid, ik), -99),
                     vt=pop.get((mid, tk), np.nan), vi=pop.get((mid, ik), np.nan)))
P = pd.DataFrame(rows)
P['gen_t'] = P.pt < 0; P['gen_i'] = P.pi < 0
print('hard pairs: impostor generated', int(P[P.kind=='hard'].gen_i.sum()), '/', int((P.kind=='hard').sum()))
print('correct pairs: rank2 generated', int(P[P.kind=='correct'].gen_i.sum()), '/', int((P.kind=='correct').sum()))
pol = P[(P.pt >= 0) & (P.pi >= 0) & P.vt.notna() & P.vi.notna()]
for kind in ['hard', 'correct']:
    s = pol[pol.kind == kind]
    for h in (0, 1):
        x = s[s.half == h]
        if len(x):
            a = float((x.vt > x.vi).mean() + 0.5 * (x.vt == x.vi).mean())
            print(f'pool-vs-pool {kind} half{h}: n={len(x)} pop acc={a:.3f}')
