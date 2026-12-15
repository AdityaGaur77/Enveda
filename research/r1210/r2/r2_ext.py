"""Extensions of p531r2b (0.535) priced on the 195 v69 bench, each with a jitter control
(same region, same fire count, random lists, same mechanical move, 2000 draws)."""
import pickle, numpy as np, pandas as pd
from pathlib import Path
W=Path('analysis/deepseek/work')
c=pd.read_parquet(W/'web1208_v69_cands.parquet')
S={x['qk']:x for x in pickle.load(open(W/'web1208_v69_scores.pkl','rb'))['rows']}
F=pd.read_parquet(W/'r13_fires.parquet').set_index('qk')
def z(v):
    v=np.asarray(v,float); ok=np.isfinite(v); v=np.where(ok,v,np.nanmean(v) if ok.any() else 0.); s=v.std()
    return (v-v.mean())/s if s>0 else v*0
SC=('v10','v9','cp','v11')
R=[]
for qk,g in c.groupby('qk'):
    if qk not in F.index: continue
    g=g.sort_values('final_rank'); L=list(g.smiles); x=S[qk]; pos={str(s):i for i,s in enumerate(x['smiles'])}
    try: o=[pos[s] for s in L]
    except KeyError: continue
    Z=np.array([z(np.asarray(x[a],float)[o]) for a in SC])          # 4 x n
    f=F.loc[qk]
    R.append(dict(qk=qk,t=int(f.trank),pol=f.pol,mh=int(f.has_mh),lib=float(f.lib),
        v12=int(((Z[:,1]-Z[:,0])>0).sum()) if Z.shape[1]>1 else 0,
        r3_over=bool(Z.shape[1]>2 and ((Z[:,2]-Z[:,0])>0).all() and ((Z[:,2]-Z[:,1])>0).all()),
        m12=float((Z[:,1]-Z[:,0]).min()) if Z.shape[1]>1 else -9))
D=pd.DataFrame(R); t=D.t.values
rr=lambda a: np.where(a>=1,1/np.maximum(a,1),0.)
def mv12(a,f): a=a.copy(); a[f&(t==1)]=2; a[f&(t==2)]=1; return a
def mv3(a,f):  a=a.copy(); a[f&(t==3)]=1; a[f&(t==1)]=2; a[f&(t==2)]=3; return a   # [r3, r1, r2, ...]
rng=np.random.default_rng(0)
def price(name,U,fire,move=mv12):
    f=fire&U; d=(rr(move(t,f))-rr(t)).sum(); idx=np.where(U)[0]; jj=[]
    for _ in range(2000):
        j=np.zeros(len(t),bool); j[rng.choice(idx,f.sum(),replace=False)]=True; jj.append((rr(move(t,j))-rr(t)).sum())
    b=[]; 
    for _ in range(2000):
        s=rng.choice(idx,len(idx)); b.append(((rr(move(t,f))-rr(t))[s]).sum())
    print(f'{name:44s} region {U.sum():3d} fires {f.sum():2d} gain {d:+5.2f} CI[{np.quantile(b,.025):+.2f},{np.quantile(b,.975):+.2f}] '
          f'jitter p95 {np.quantile(jj,.95):+.2f}  {"ABOVE" if np.quantile(b,.025)>np.quantile(jj,.95) else ""}')
low=D.lib.values<0.825; nw=(D.pol!='pos').values; cov=D.mh.values==1; r2=D.m12.values>0
price('V0 r2b: non-weak covered, 4/4',nw&cov&low,r2)
price('V1 weak-like (pos only) covered, 4/4',~nw&cov&low,r2)
price('V0+V1 all covered low-lib, 4/4',cov&low,r2)
price('V2 non-weak covered, 3/4 vote',nw&cov&low,D.v12.values>=3)
price('V2w all covered low-lib, 3/4 vote',cov&low,D.v12.values>=3)
price('V4 non-weak ICE-blind, 4/4',nw&~cov&low,r2)
price('V5 lib>=0.825 lists, 4/4',~low,r2)
price('V3 rank-3 over r1 and r2 (no r2 fire), all low',low&~r2,D.r3_over.values,mv3)

print('\n--- halves (md5 of qk) and jitter mean ---')
import hashlib
h=np.array([int(hashlib.md5(q.encode()).hexdigest(),16)%2 for q in D.qk])
def halves(name,U,fire):
    f=fire&U; d=rr(mv12(t,f))-rr(t); idx=np.where(U)[0]; jj=[]
    for _ in range(2000):
        j=np.zeros(len(t),bool); j[rng.choice(idx,f.sum(),replace=False)]=True; jj.append((rr(mv12(t,j))-rr(t)).sum())
    print(f'{name:40s} half0 {d[h==0].sum():+.2f} ({(f&(h==0)).sum()} fires)  half1 {d[h==1].sum():+.2f} ({(f&(h==1)).sum()})  '
          f'resc {(f&(t==2)).sum()} brk {(f&(t==1)).sum()}  jitter mean {np.mean(jj):+.2f}')
halves('V0 r2b',nw&cov&low,r2)
halves('V1 weak covered 4/4',~nw&cov&low,r2)
halves('V2 non-weak covered 3/4',nw&cov&low,D.v12.values>=3)
halves('V2 minus V0 (3/4 but not 4/4) non-weak',nw&cov&low,(D.v12.values>=3)&~r2)
halves('V1w weak covered 3/4',~nw&cov&low,D.v12.values>=3)
