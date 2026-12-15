"""R* (swap 1<->2 when V10,V9,CP,V11 all z-prefer rank 2, lib<0.825) priced on NON-WEAK bench lists only.
weak = all spectra positive (bench has no ExtLib flag, so pos lists = weak). Arm split: has_mh (ICE-covered in prod) vs not."""
import numpy as np, pandas as pd
W='analysis/deepseek/work/'
D=pd.read_parquet(W+'r13_feats.parquet').set_index('qk').join(pd.read_parquet(W+'r13_fires.parquet').set_index('qk')[['m4']])
tr=D.trank.values.astype(float); rr=lambda t: np.where(t>=1,1/np.maximum(t,1),0.)
def sw(t,f): t=t.copy(); i=np.where(f)[0]; t[i]=np.where(tr[i]==2,1.,np.where(tr[i]==1,2.,tr[i])); return t
fire=(D.m4.values>0)&(D.lib.values<0.825)
nonweak=(D.pol!='pos').values
rng=np.random.default_rng(0)
def rep(name,U):
    idx=np.where(U)[0]; f=fire&U; dv=rr(sw(tr,f))-rr(tr)
    b=[dv[rng.choice(idx,len(idx))].sum() for _ in range(2000)]
    jj=[]
    for _ in range(2000):
        j=np.zeros(len(tr),bool); j[rng.choice(idx,f.sum(),replace=False)]=True; jj.append((rr(sw(tr,j))-rr(tr)).sum())
    print(f'{name:26s} lists {U.sum():3d} fires {f.sum():2d} resc {int(((tr==2)&f).sum())} brk {int(((tr==1)&f).sum())} '
          f'net_units {dv.sum():+.2f} CI[{np.quantile(b,.025):+.2f},{np.quantile(b,.975):+.2f}] jitter p95 {np.quantile(jj,.95):+.2f}  '
          f'r1 {int((tr[idx]==1).sum())} r2 {int((tr[idx]==2).sum())}')
rep('all',np.ones(len(tr),bool))
rep('weak-like (pos only)',~nonweak)
rep('non-weak (both+neg)',nonweak)
rep('non-weak, has [M+H]+ (arm b)',nonweak&(D.has_mh.values==1))
rep('non-weak, no [M+H]+ (arm a)',nonweak&(D.has_mh.values==0))
print(D[fire&nonweak][['trank','pol','prim_ad','has_mh','lib','m4','agree_n']].sort_values('m4',ascending=False))
