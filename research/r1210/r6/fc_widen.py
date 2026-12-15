"""R6 task 2: widen the FC rank-1 rule (cell 37 _fc_evidence_order). Replays FC with the notebook formula on
(a) v69 np-example lists (final order) and (b) leak-free non-example lists r5/r8 (order = z(san)+a*neural z-sum+noise).
Priors approximated from local files: lsid/lpmid = popularity-prior pool arrays, lotus = lotus_ik14_counts.n_ref,
breadth = bits of pool src (1..2 bits; the notebook's annotation mask has up to 4). Non-pool keys get zeros (notebook has PubChemLite for them).
Variants change only which FC winners may take rank 1. Gain is vs the CURRENT rule (cap index 3, scale 1.35)."""
import pickle, hashlib, math, numpy as np, pandas as pd
from collections import Counter
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
from rdkit.Chem.Descriptors import ExactMolWt
RDLogger.DisableLog('rdApp.*'); rng=np.random.default_rng(1); W='analysis/deepseek/work/'
P=pd.read_parquet('ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet',columns=['key','src'])
E='ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/'
P['lsid']=np.load(E+'pool_lsid.npy').astype(float); P['lpmid']=np.load(E+'pool_lpmid.npy').astype(float)
LO=pd.read_parquet('ext/lotus/lotus_ik14_counts.parquet').n_ref
PR={k:(ls,lp,float(LO.get(k,0)),int(s)) for k,s,ls,lp in zip(P.key,P.src,P.lsid,P.lpmid)}
print('lsid/lpmid look like', P.lsid.describe()[['mean','max']].round(2).to_dict(), P.lpmid.describe()[['mean','max']].round(2).to_dict())
FM={}
def form(s):
    if s not in FM:
        m=Chem.MolFromSmiles(s); FM[s]=(CalcMolFormula(m),ExactMolWt(m)) if m else (None,None)
    return FM[s]
def fc_scores(keys,smis,neutral,scale=1.35):
    rows=[form(s) for s in smis]; F=Counter()
    for i,(f,_) in enumerate(rows[:10]):
        if f: F[f]+=1/math.sqrt(1+i)
    tot=sum(F.values()); out=[]
    for i,(k,(f,m)) in enumerate(zip(keys,rows)):
        ls,lp,lo,src=PR.get(k,(0,0,0,0))
        docs=.46*min(1,lp/3)+.31*min(1,math.log1p(lo)/2)+.13*min(1,ls/5)+.10*min(1,bin(src).count('1')/4)
        ppm=abs(m-neutral)/neutral*1e6 if (m and neutral) else None
        ms=math.exp(-.5*(ppm/5)**2) if ppm is not None else .5
        cons=F[f]/tot if (tot and f) else 0
        out.append(-math.log1p(i)+scale*(.75*ms+.5*cons+1.10*docs))
    return np.array(out)
def winner(sc,cap):            # index FC puts at rank 1 under the cap rule (cap None = no cap)
    w=int(np.argmax(sc)); return w if (w==0 or cap is None or w<=cap) else 0
def load():
    sets={}
    c=pd.read_parquet(W+'web1208_v69_cands.parquet').sort_values(['qk','final_rank'])
    q=pd.read_parquet(W+'web1208_v69_q.parquet').set_index('key')
    sets['v69 (np-examples)']=[dict(qk=k,L=list(g.skey)[:25],S=list(g.smiles)[:25],neu=float(q.loc[k,'neutral'])) for k,g in c.groupby('qk')]
    NN=('v10','v9','cp','v11')
    def fz(v):
        v=np.asarray(v,float); s=np.nanstd(v); return np.nan_to_num((v-np.nanmean(v))/s) if s>0 else np.zeros(len(v))
    for a in (0.6,1.0):
        D=[]
        for f in ('r5_scores_300.pkl','r5_scores_1000.pkl','r8_tims_scores_300.pkl'):
            for r in pickle.load(open(W+f,'rb'))['rows']:
                if len(r['keys'])<2 or r['qk'] not in r['keys']: continue
                raw={k:np.asarray(r[k],float) for k in NN+('san',)}
                nz=sum(w*fz(raw[k]) for k,w in zip(NN,(.48,.22,.16,.14)) if np.isfinite(raw[k]).any())
                sc=fz(raw['san'])+a*nz+.6*rng.normal(size=len(nz)); o=np.argsort(-sc)[:25]
                t=r['smiles'][r['keys'].index(r['qk'])]; D.append(dict(qk=r['qk'],L=[r['keys'][i] for i in o],S=[r['smiles'][i] for i in o],neu=form(t)[1]))
        sets[f'off-example r5+r8 order a={a}']=D
    return sets
def rr(L,qk): return 1/(L.index(qk)+1) if qk in L else 0.
def apply(d,cap,scale=1.35):
    sc=fc_scores(d['L'],d['S'],d['neu'],scale); w=winner(sc,cap)
    return [d['L'][w]]+[x for j,x in enumerate(d['L']) if j!=w]
VAR=[('F1 cap rank<=6',5,1.35),('F2 cap rank<=10',9,1.35),('F3 no cap',None,1.35),('F4 scale 1.7 cap 4',3,1.7),('F5 scale 1.0 cap 4 (narrow)',3,1.0)]
for name,D in load().items():
    base=[apply(d,3) for d in D]; b=np.array([rr(L,d['qk']) for L,d in zip(base,D)])
    h=np.array([int(hashlib.md5(d['qk'].encode()).hexdigest(),16)%2 for d in D])
    off=np.array([rr(d['L'],d['qk']) for d in D])
    print(f'\n== {name}: {len(D)} lists | MRR no-FC {off.mean():.3f} current FC {b.mean():.3f} | current FC moves r1 on {sum(B[0]!=d["L"][0] for B,d in zip(base,D))}')
    for nm,cap,scl in VAR:
        A=[apply(d,cap,scl) for d in D]; g=np.array([rr(L,d['qk']) for L,d in zip(A,D)])-b
        f=np.array([x[0]!=y[0] for x,y in zip(A,base)])
        jit=[]
        for _ in range(500):
            idx=rng.choice(len(D),f.sum(),replace=False); s=0
            for i in idx:
                L=base[i]; j=int(rng.integers(4,min(10,len(L)))) if len(L)>5 else len(L)-1
                s+=rr([L[j]]+[x for k,x in enumerate(L) if k!=j],D[i]['qk'])-rr(L,D[i]['qk'])
            jit.append(s)
        print(f'{nm:30s} r1 changes {f.sum():3d} resc {(g>0).sum():2d} brk {(g<0).sum():2d} gain {g.sum():+5.2f} | halves {g[h==0].sum():+.2f}/{g[h==1].sum():+.2f} | jitter p95 {np.quantile(jit,.95):+.2f}')
