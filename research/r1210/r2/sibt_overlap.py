"""SIB-T (transductive sibling swap) on the 195 v69 bench: references = OTHER bench molecules' PIPELINE rank-1
answers (never truths), optionally only spectral-network neighbours (modified cosine) or confident lists.
Swap 1<->2 when rank 2 is a near-twin (Tanimoto) of a reference and rank 1 is not. Applied after r2b (as an_sib3).
Controls: jitter (random lists, same count, 2000 draws), md5 halves, and a SHUFFLED-reference control
(each query gets another query's reference set) to show the gain needs the real family links."""
import hashlib, numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
W='analysis/deepseek/work/'; G=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
c=pd.read_parquet(W+'web1208_v69_cands.parquet').sort_values(['qk','final_rank'])
F=pd.read_parquet(W+'r13_fires.parquet').set_index('qk')
SP=pd.read_parquet(W+'web1208_np_spectra.parquet')
fp=lambda s: (lambda m: G.GetFingerprint(m) if m is not None else None)(Chem.MolFromSmiles(s))
Q=[q for q in c.qk.unique() if q in F.index]
L={q:list(g.smiles)[:25] for q,g in c.groupby('qk')}; T={q:list(g.is_truth)[:25] for q,g in c.groupby('qk')}
R1={q:fp(L[q][0]) for q in Q}
# --- modified cosine between molecules (max over same-polarity spectrum pairs) ---
def mcos(a,b,tol=0.01):
    (ma,ia,pa),(mb,ib,pb)=a,b; ia=np.sqrt(ia/ia.max()); ib=np.sqrt(ib/ib.max()); d=pa-pb; pairs=[]
    for sh in (0.0,d):
        j=np.searchsorted(mb+sh,ma)
        for k in (-1,0):
            jj=np.clip(j+k,0,len(mb)-1); ok=np.abs(mb[jj]+sh-ma)<=tol
            for i in np.where(ok)[0]: pairs.append((ia[i]*ib[jj[i]],i,jj[i]))
    pairs.sort(reverse=True); ua=set(); ub=set(); s=0.0; n=0
    for v,i,j in pairs:
        if i in ua or j in ub: continue
        ua.add(i); ub.add(j); s+=v; n+=1
    return s/np.sqrt((ia**2).sum()*(ib**2).sum()), n
S={}
for q,g in SP.groupby('key'):
    S[q]=[(np.asarray(r.mzs,float),np.asarray(r.its,float),float(r.precursor_mz),r.pol) for r in g.itertuples() if len(r.mzs)>=3]
def edge(a,b):
    best=0.0
    for x in S.get(a,[]):
        for y in S.get(b,[]):
            if x[3]!=y[3]: continue
            o=np.argsort(x[0]); p=np.argsort(y[0])
            v,n=mcos((x[0][o],x[1][o],x[2]),(y[0][p],y[1][p],y[2]))
            if n>=4: best=max(best,v)
    return best
E={}
for i,a in enumerate(Q):
    for b in Q[i+1:]:
        e=edge(a,b); E[(a,b)]=E[(b,a)]=e
print('edges >=0.6:',sum(v>=0.6 for v in E.values())//2,' >=0.5:',sum(v>=0.5 for v in E.values())//2)
lib={q:float(F.loc[q].lib) for q in Q}
def refs(q,mode,src=None):
    src=src or q; out=[]
    for o in Q:
        if o in (q,src): continue
        if mode=='all' or (mode=='conf' and lib[o]>=0.825) or (mode.startswith('net') and E.get((src,o),0)>=float(mode[3:])):
            if R1[o] is not None: out.append(R1[o])
    return out
def sib(s,rf):
    f=fp(s); return max(DataStructs.BulkTanimotoSimilarity(f,rf)) if (f is not None and rf) else 0.0
rows=[]
for q in Q:
    f=F.loc[q]; t=T[q].index(1)+1 if 1 in T[q] else 0
    r2b=(f.pol!='pos') and f.has_mh==1 and f.lib<0.825 and f.m4>0
    top=L[q][:2]
    if r2b and len(top)==2: top=top[::-1]; t={1:2,2:1}.get(t,t)
    rows.append(dict(qk=q,t=t,lib=f.lib,top=top))
D=pd.DataFrame(rows); t=D.t.values; rr=lambda a: np.where(a>=1,1/np.maximum(a,1),0.)
def mv(a,f): a=a.copy(); o=f&(a==1); w=f&(a==2); a[o]=2; a[w]=1; return a
h=np.array([int(hashlib.md5(q.encode()).hexdigest(),16)%2 for q in D.qk]); rng=np.random.default_rng(0)
low=(D.lib.values<0.825)
def run(mode,thr,gap,shuffle=False):
    perm=dict(zip(Q,rng.permutation(Q))) if shuffle else None
    s1=[];s2=[]
    for r in D.itertuples():
        rf=refs(r.qk,mode,perm[r.qk] if shuffle else None)
        s1.append(sib(r.top[0],rf)); s2.append(sib(r.top[1],rf) if len(r.top)>1 else 0.)
    s1=np.array(s1); s2=np.array(s2); fire=low&(s2>=thr)&(s2>s1+gap)
    d=rr(mv(t,fire))-rr(t); return fire,d
def price(name,mode,thr,gap):
    fire,d=run(mode,thr,gap); idx=np.where(low)[0]; jj=[]
    for _ in range(2000):
        j=np.zeros(len(t),bool); j[rng.choice(idx,fire.sum(),replace=False)]=True; jj.append((rr(mv(t,j))-rr(t)).sum())
    sh=[run(mode,thr,gap,True)[1].sum() for _ in range(20)]
    print(f'{name:28s} fires {fire.sum():2d} resc {(d>0).sum()} brk {(d<0).sum()} gain {d.sum():+.2f} | halves {d[h==0].sum():+.1f}/{d[h==1].sum():+.1f} '
          f'| jitter p95 {np.quantile(jj,.95):+.2f} | shuffled-refs mean {np.mean(sh):+.2f} p95 {np.quantile(sh,.95):+.2f}')

import pyarrow.parquet as pq
ex=pq.read_table('data/train.parquet',columns=['ingest_lib','inchikey14','normalized_smiles'],filters=[('ingest_lib','=','enveda-np-examples')]).to_pandas().drop_duplicates('inchikey14')
EXF={k:fp(x) for k,x in zip(ex.inchikey14,ex.normalized_smiles)}
fire,d=run('net0.6',0.6,0.2)
sibf=[]
for r in D.itertuples():
    rf=[v for k,v in EXF.items() if k!=r.qk and v is not None]
    a=sib(r.top[0],rf); b=sib(r.top[1],rf) if len(r.top)>1 else 0
    sibf.append(r.lib<0.825 and b>=0.7 and b>a+0.2)
sibf=np.array(sibf)
print('SIB-T fires',list(D.qk[fire]),'d',list(d[fire]))
print('SIB fires',list(D.qk[sibf]))
print('overlap',int((fire&sibf).sum()),' union gain',(rr(mv(t,fire|sibf))-rr(t)).sum())
