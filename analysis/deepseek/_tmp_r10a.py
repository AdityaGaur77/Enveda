import json, numpy as np, pandas as pd
from pathlib import Path
R=Path(r'C:/Users/adity/Downloads/Enveda'); W=R/'analysis/deepseek/work'

def mrr25(r):
    return 1.0/r if (r is not None and r<=25) else 0.0

def load_res(name):
    d=json.load(open(W/name))
    return d['results'], d.get('meta',{})

def sweep_stats(res, sk, dp):
    rows=[r['sweep'][f'san{sk}_d{dp}'] for r in res]
    n=len(rows)
    ranks=[x['fused_rank'] for x in rows]
    present=[r for r in ranks if r is not None]
    return dict(n=n,kept0=sum(x['kept0'] for x in rows),kept1=sum(x['kept1'] for x in rows),
                top1=sum(1 for r in present if r<=1),top3=sum(1 for r in present if r<=3),top25=sum(1 for r in present if r<=25),
                mrr25_all=sum(mrr25(r) for r in ranks)/n,
                mrr25_present=(sum(mrr25(r) for r in present)/len(present) if present else 0))

for name in ['r10_pipe_full.json']:
    res,meta=load_res(name)
    print('==',name,'n',len(res),'meta',meta)
    # truth in pool
    tp=sum(1 for r in res if r['truth_idx'] is not None)
    print(' truth_in_pool',tp,'/',len(res))
    for sk in [500,1000]:
        for dp in [100]:
            s=sweep_stats(res,sk,dp)
            print(f' san{sk} d{dp}: kept0 {s["kept0"]}/{s["n"]}={s["kept0"]/s["n"]:.3f} kept1 {s["kept1"]}/{s["n"]}={s["kept1"]/s["n"]:.3f} top1 {s["top1"]} top3 {s["top3"]} top25 {s["top25"]} MRR25all {s["mrr25_all"]:.4f} MRR25pres {s["mrr25_present"]:.4f}')
    # random controls
    for sk in [500,1000]:
        vals=[]
        for r in res: vals.append(min(sk,r['n'])/r['n'])
        print(' random san',sk,'recall',np.mean(vals))
    for dp in [100]:
        print(f' random rank d{dp} top1 {1/dp:.4f} top3 {3/dp:.4f} top25 {25/dp:.4f} mrr25 {sum(1/i for i in range(1,26))/dp:.4f}')
    # per bucket by pool size
    # need pool sizes
    # use r['n']
    buckets=[(0,2000,'<=2000'),(2001,5000,'2001-5000'),(5001,10000,'5001-10000'),(10001,10**9,'>10000')]
    for lo,hi,bn in buckets:
        sub=[r for r in res if lo<=r['n']<=hi]
        if not sub: continue
        s=sweep_stats(sub,500,100)
        print(f' bucket {bn} n={len(sub)} truth_in={sum(1 for r in sub if r["truth_idx"] is not None)} kept0={s["kept0"]} kept1={s["kept1"]} top1={s["top1"]} top3={s["top3"]} top25={s["top25"]} mrr25all={s["mrr25_all"]:.4f}')

# leak split for 104
leak=pd.read_csv(W/'r9_sanpier_leak.csv')
leak_map=dict(zip(leak['key'].astype(str), leak['sanpier_split'].astype(str)))
res,_=load_res('r10_pipe_full.json')
print('\nLEAK SPLIT san500 d100 (full pools):')
for split_name in ['train','validation']:
    rows=[r for r in res if leak_map.get(r['qk'])==split_name]
    srows=[r['sweep']['san500_d100'] for r in rows]
    ranks=[x['fused_rank'] for x in srows]
    present=[r for r in ranks if r is not None]
    print(f' {split_name} n={len(rows)} kept0={sum(x["kept0"] for x in srows)} kept1={sum(x["kept1"] for x in srows)} top1={sum(1 for r in present if r<=1)} top3={sum(1 for r in present if r<=3)} top25={sum(1 for r in present if r<=25)} mrr25all={sum(mrr25(r) for r in ranks)/len(rows):.4f}')
