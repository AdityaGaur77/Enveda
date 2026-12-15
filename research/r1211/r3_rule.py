"""Extend R* (r2b, board 0.535) to rank 3: move rank j (2 or 3) to rank 1 when V10,V9,CP,V11 all z-prefer it over
rank 1 AND over every rank between. Priced on the v69 NP bench (195 lists), weak (pos-only) vs non-weak, lib<0.825,
with a random-jitter control (same fire count, random lists, moving rank 2 or 3 at the same mix)."""
import pickle, numpy as np, pandas as pd
from pathlib import Path
W=Path('analysis/deepseek/work'); ROOT=Path('.')
c=pd.read_parquet(W/'web1208_v69_cands.parquet')
S={x['qk']:x for x in pickle.load(open(W/'web1208_v69_scores.pkl','rb'))['rows']}
F=pd.read_parquet(W/'r13_fires.parquet').set_index('qk')
def z(v):
    v=np.asarray(v,float); ok=np.isfinite(v); v=np.where(ok,v,np.nanmean(v) if ok.any() else 0.); s=v.std()
    return (v-v.mean())/s if s>0 else v*0
SC=('v10','v9','cp','v11'); rows=[]
for qk,g in c.groupby('qk'):
    if qk not in F.index: continue
    g=g.sort_values('final_rank'); L=list(g.smiles); x=S[qk]; pos={str(s):i for i,s in enumerate(x['smiles'])}
    try: o=[pos[s] for s in L]
    except KeyError: continue
    Z=np.array([z(np.asarray(x[a],float)[o]) for a in SC])  # 4 x n
    def beats(j,i): return bool((Z[:,j]>Z[:,i]).all())
    j2 = 1 if len(L)>1 and beats(1,0) else None
    j3 = 2 if len(L)>2 and beats(2,0) and beats(2,1) else None
    f=F.loc[qk]; rows.append(dict(qk=qk,trank=int(f.trank),lib=float(f.lib),weak=f.pol=='pos',j2=j2,j3=j3))
D=pd.DataFrame(rows); tr=D.trank.values
rr=lambda t: np.where(t>=1,1/np.maximum(t,1),0.)
def move(t,j):  # move 0-based index j to front; return new 1-based truth rank
    t=t.copy()
    for i,jj in enumerate(j):
        if jj is None or t[i]==0: continue
        k=jj+1
        if t[i]==k: t[i]=1
        elif t[i]<k: t[i]+=1
    return t
rng=np.random.default_rng(0)
def rep(name,U,rule):
    J=[rule(r) if u else None for r,u in zip(D.itertuples(),U)]
    f=np.array([j is not None for j in J]); dv=rr(move(tr,J))-rr(tr)
    idx=np.where(U)[0]; jit=[]
    mix=[j for j in J if j is not None]
    for _ in range(2000):
        JJ=[None]*len(tr)
        for i,j in zip(rng.choice(idx,f.sum(),replace=False),mix): JJ[i]=j
        jit.append((rr(move(tr,JJ))-rr(tr)).sum())
    b=[dv[rng.choice(idx,len(idx))].sum() for _ in range(2000)]
    resc=sum(1 for j,t in zip(J,tr) if j is not None and t==j+1); brk=sum(1 for j,t in zip(J,tr) if j is not None and t==1)
    print(f'{name:34s} lists {U.sum():3d} fires {f.sum():2d} resc {resc} brk {brk} net {dv.sum():+.2f} '
          f'CI[{np.quantile(b,.025):+.2f},{np.quantile(b,.975):+.2f}] jitter mean {np.mean(jit):+.2f} p95 {np.quantile(jit,.95):+.2f}')
low=(D.lib<0.825).values; wk=D.weak.values
nn=lambda v: None if v is None or v!=v else int(v)
R2=lambda r: nn(r.j2)
R3=lambda r: nn(r.j3) if nn(r.j2) is None else None          # rank 3 only where the rank-2 rule did not fire
R23=lambda r: nn(r.j2) if nn(r.j2) is not None else nn(r.j3)
for nm,U in [('all lib<.825',low),('weak lib<.825',low&wk),('non-weak lib<.825',low&~wk)]:
    for rn,R in [('R2',R2),('R3 add-on',R3),('R2+R3',R23)]: rep(f'{nm} | {rn}',U,R)
print('truth rank counts', pd.Series(tr).value_counts().sort_index().head(6).to_dict())

# --- r2w detail: weak lists split by ICE coverage proxy ([M+H]+ present) and by bench half
H=F.reindex(D.qk); D['has_mh']=H.has_mh.values; D['half']=H.half.values
mh=(D.has_mh==1).values
rep('weak lib<.825 [M+H]+ (arm b) R2',low&wk&mh,R2)
rep('weak lib<.825 no [M+H]+ R2',low&wk&~mh,R2)
for h in ('fit','test'):
    rep(f'weak lib<.825 half={h} R2',low&wk&(D.half==h).values,R2)

# --- independent check of r2d (3 of 4 votes, rank 2) on non-weak ICE-covered lists
V2=[]
for qk in D.qk:
    x=S[qk]; g=c[c.qk==qk].sort_values('final_rank'); L=list(g.smiles); pos={str(s):i for i,s in enumerate(x['smiles'])}; o=[pos[s] for s in L]
    V2.append(sum(float(np.asarray(x[a],float)[o][1])>float(np.asarray(x[a],float)[o][0]) for a in SC) if len(L)>1 else 0)
D['v2']=V2
R2_3=lambda r: 1 if r.v2>=3 else None
R2_3only=lambda r: 1 if r.v2==3 else None
nwmh=low&~wk&mh
rep('non-weak [M+H]+ R2 4/4 (=r2b)',nwmh,R2)
rep('non-weak [M+H]+ R2 3/4 only',nwmh,R2_3only)
rep('non-weak [M+H]+ R2 >=3/4 (=r2d)',nwmh,R2_3)
for h in ('fit','test'): rep(f'  r2d half={h}',nwmh&(D.half==h).values,R2_3)
rep('weak [M+H]+ R2 3/4 only',low&wk&mh,R2_3only)
