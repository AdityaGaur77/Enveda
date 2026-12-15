import json, numpy as np, pandas as pd
from pathlib import Path
R=Path(r'C:/Users/adity/Downloads/Enveda'); W=R/'analysis/deepseek/work'
def mrr25(r):
    return 1.0/r if (r is not None and r<=25) else 0.0
def load_res(name):
    d=json.load(open(W/name)); return d['results'], d.get('meta',{})
def sweep_stats(res, sk, dp):
    rows=[r['sweep'][f'san{sk}_d{dp}'] for r in res]
    n=len(rows); ranks=[x['fused_rank'] for x in rows]; present=[r for r in ranks if r is not None]
    return dict(n=n,kept0=sum(x['kept0'] for x in rows),kept1=sum(x['kept1'] for x in rows),
                top1=sum(1 for r in present if r<=1),top3=sum(1 for r in present if r<=3),top25=sum(1 for r in present if r<=25),
                mrr25_all=sum(mrr25(r) for r in ranks)/n,
                mrr25_present=(sum(mrr25(r) for r in present)/len(present) if present else 0))

res,meta=load_res('r10_pipe_sanval.json')
print('sanval n',len(res),'meta',meta)
tp=sum(1 for r in res if r['truth_idx'] is not None)
print('truth_in_pool',tp,'/',len(res))
for sk in [500,1000]:
    for dp in [100]:
        s=sweep_stats(res,sk,dp)
        print(f' san{sk} d{dp}: kept0 {s["kept0"]}/{s["n"]}={s["kept0"]/s["n"]:.3f} kept1 {s["kept1"]}/{s["n"]}={s["kept1"]/s["n"]:.3f} top1 {s["top1"]} top3 {s["top3"]} top25 {s["top25"]} MRR25all {s["mrr25_all"]:.4f} MRR25pres {s["mrr25_present"]:.4f}')
for sk in [500,1000]:
    vals=[min(sk,r['n'])/r['n'] for r in res]
    print(' random san',sk,'recall',np.mean(vals))
print(f' random rank d100 top1 {0.01:.4f} top3 {0.03:.4f} top25 {0.25:.4f} mrr25 {sum(1/i for i in range(1,26))/100:.4f}')
buckets=[(0,2000,'<=2000'),(2001,5000,'2001-5000'),(5001,10000,'5001-10000'),(10001,10**9,'>10000')]
for lo,hi,bn in buckets:
    sub=[r for r in res if lo<=r['n']<=hi]
    if not sub: continue
    s=sweep_stats(sub,500,100)
    print(f' bucket {bn} n={len(sub)} truth_in={sum(1 for r in sub if r["truth_idx"] is not None)} kept0={s["kept0"]} kept1={s["kept1"]} top1={s["top1"]} top3={s["top3"]} top25={s["top25"]} mrr25all={s["mrr25_all"]:.4f}')

# pricing for both
def pmf_and_price(res, sk, dp):
    pmf=np.zeros(31)
    ranks=[r['sweep'][f'san{sk}_d{dp}']['fused_rank'] for r in res]
    for rr in ranks:
        if rr is not None and rr<=30: pmf[rr]+=1
    pmf=pmf/len(res)
    P_R1,P_25,P_625,P_ABS,Q=0.490,0.0846,0.0331,0.392,0.865
    w2,w3,w45=71/123,34/123,18/123
    rank_share={1:P_R1,2:P_25*w2,3:P_25*w3,4:P_25*w45/2,5:P_25*w45/2}
    for exp in np.arange(0.5,3.0,0.005):
        w=1/(np.arange(6,26)-5)**exp; w/=w.sum()
        if (w/np.arange(6,26)).sum()<=0.121: break
    for r,wi in zip(range(6,26),w): rank_share[r]=P_625*wi
    def loss_present(slots):
        return sum(share*max(0.0,1/r - (1/(r+sum(1 for s in slots if s<=r)) if r+sum(1 for s in slots if s<=r)<=25 else 0.0)) for r,share in rank_share.items())
    def gain_absent(slots,p,q=Q):
        return P_ABS*q*sum(p[j]/s for j,s in enumerate(slots,start=1))
    out=dict(top1=float(pmf[1]),top3=float(pmf[1:4].sum()),top25=float(pmf[1:26].sum()))
    for name,slots in [('rank2',[2]),('rank2+4+6',[2,4,6]),('rank3+5',[3,5])]:
        g=gain_absent(slots,pmf); l=loss_present(slots); out[name]=dict(gain=g,loss=l,net=g-l)
    return out

for nm in ['r10_pipe_full.json','r10_pipe_sanval.json']:
    res,_=load_res(nm)
    p=pmf_and_price(res,500,100)
    print('PRICE',nm, 'top1',p['top1'],'top3',p['top3'],'top25',p['top25'])
    for k in ['rank2','rank2+4+6','rank3+5']:
        print(' ',k,p[k])
