"""Calibration + near-tie-gated feature screen on r5 clean."""
import sys, numpy as np
sys.path.insert(0, 'analysis/deepseek')
from n3_harness import build, zlist, halves, K
from a_lists import rr, after

D, F = build(); N = len(D); h = halves(D)
idx = {d['qk']: i for i, d in enumerate(D)}
def hg(res):
    return (sum(g for q,j,g,t in res if h[idx[q]]==0)/max(1,int((h==0).sum())),
            sum(g for q,j,g,t in res if h[idx[q]]==1)/max(1,int((h==1).sum())))

print('base gap distribution (rank1-rank2):',
      np.round(np.percentile([d['base'][0]-d['base'][1] for d in D if len(d['L'])>1], [10,25,50,75,90]), 3))
for eps in (0.05,0.1,0.2,0.3,0.5):
    print(' lists with gap<', eps, sum(1 for d in D if len(d['L'])>1 and d['base'][0]-d['base'][1] < eps))

# --- calibration: 4/4 neural agreement rank-2 swap (closed family, reference price) ---
def neural44(D, need=4):
    res=[]
    for d in D:
        Z=d['Z']
        votes=sum(1 for k in Z if len(d['L'])>1 and Z[k][1]>Z[k][0])
        if len(d['L'])>1 and votes>=need:
            res.append((d['qk'],1,after(d,1)-rr(d['t']),d['t']))
    return res
for need in (4,3):
    r=neural44(D,need); g=sum(x[2] for x in r)/N
    print(f'neural {need}/4 rank2 swap: fires {len(r)} resc {sum(1 for x in r if x[3]==2)} '
          f'brk {sum(1 for x in r if x[3]==1)} gain {g:+.4f} fit/test {hg(r)[0]:+.4f}/{hg(r)[1]:+.4f}')

# --- near-tie gated feature promotion ---
FEATS=[k for k in F[D[0]['qk']] if isinstance(F[D[0]['qk']][k], np.ndarray)]
rows=[]
for eps in (0.05,0.1,0.2,0.3):
    for key in FEATS:
        for sign in (1,-1):
            # gate: base gap < eps. pick argmax margin over j in 1..K
            best=None
            for dl in np.arange(0.0,2.01,0.1):
                res=[]
                for d in D:
                    if len(d['L'])<2 or d['base'][0]-d['base'][1]>=eps: continue
                    z=sign*zlist(F[d['qk']][key]); j=int(np.argmax(z[1:min(K+1,len(z))]))+1
                    if z[j]-z[0]>dl: res.append((d['qk'],j,after(d,j)-rr(d['t']),d['t']))
                if len(res)<4: continue
                gf=sum(g for q,j,g,t in res if h[idx[q]]==0)/max(1,int((h==0).sum()))
                if best is None or gf>best[0]: best=(gf,dl,res)
            if best is None: continue
            gf,dl,res=best
            rows.append(dict(eps=eps,feat=key,sign=sign,delta=float(dl),fires=len(res),
                             gain=sum(x[2] for x in res)/N,fit=gf,test=hg(res)[1],
                             resc=sum(1 for x in res if x[3]==x[1]+1),brk=sum(1 for x in res if x[3]==1)))
rows.sort(key=lambda r:-r['gain'])
print(f'\n{"eps":5s}{"feat":18s} sg del fire resc brk   gain     fit    test')
for r in rows[:18]:
    print(f'{r["eps"]:<5.2f}{r["feat"]:18s} {r["sign"]:+d} {r["delta"]:.1f} {r["fires"]:4d} {r["resc"]:4d} {r["brk"]:3d} '
          f'{r["gain"]:+.4f} {r["fit"]:+.4f} {r["test"]:+.4f}')
import json; json.dump(rows, open('analysis/deepseek/work/n3_screen_neartie.json','w'), indent=1)
