"""R6 task 1: arm-a challenger rules on leak-free NON-example lists (r5_scores_300/1000, r8_tims_scores_300).
Arm a lists are ICE-blind, so their order comes from non-ICE stages. Proxy order = sanpier 'san' (independent of the 4 neural
scorers that vote); second proxy = e160 neural z-sum (biased: same scorers vote). Top 25 only. Each rule swaps one challenger to rank 1.
Controls: jitter (same number of random lists in the region, random challenger of the same kind), md5 halves."""
import pickle, hashlib, numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog('rdApp.*')
W='analysis/deepseek/work/'; rng=np.random.default_rng(0)
def fz(v):
    v=np.asarray(v,float); ok=np.isfinite(v); m=np.nanmean(v) if ok.any() else 0; v=np.where(ok,v,np.nan); s=np.nanstd(v)
    return (v-m)/s if s>0 else v*0
FC={}
def form(s):
    if s not in FC:
        m=Chem.MolFromSmiles(s); FC[s]=CalcMolFormula(m) if m else None
    return FC[s]
NN=('v10','v9','cp','v11')
def lists(order):
    out=[]
    for f in ('r5_scores_300.pkl','r5_scores_1000.pkl','r8_tims_scores_300.pkl'):
        for r in pickle.load(open(W+f,'rb'))['rows']:
            if len(r['keys'])<2 or r['qk'] not in r['keys']: continue
            raw={k:np.asarray(r[k],float) for k in NN+('san',)}
            if not all(np.isfinite(raw[k]).any() for k in NN): continue
            nz=sum(w*np.nan_to_num(fz(raw[k])) for k,w in zip(NN,(.48,.22,.16,.14))); sc=raw['san'] if order=='san' else (nz if order=='neural' else np.nan_to_num(fz(raw['san']))+float(order)*nz+0.6*np.asarray(rng.normal(size=len(nz))))
            o=np.argsort(-np.nan_to_num(sc,nan=-1e9))[:25]
            L=[r['keys'][i] for i in o]; S=[r['smiles'][i] for i in o]
            Z=[fz(raw[k][o]) for k in NN]; R=[raw[k][o] for k in NN]
            out.append(dict(qk=r['qk'],src=f,L=L,S=S,Z=Z,R=R,t=L.index(r['qk'])+1 if r['qk'] in L else 0))
    return out
def rr(t): return 1/t if t>=1 else 0.
def after(d,j):          # challenger index j to rank 1, leader to 2, rest keep order
    t=d['t']
    if t==0: return 0.
    if t==j+1: return 1.
    if t==1: return .5
    return rr(t+1) if t<j+1 else rr(t)
def votes(d,j):
    return sum(np.isfinite(d['R'][k][j]) and np.isfinite(d['R'][k][0]) and d['R'][k][j]>d['R'][k][0] for k in range(4))
def agreed(d,j): return min(d['Z'][k][j]-d['Z'][k][0] for k in range(4))
def rule(name,d):
    n=len(d['L']); fl=form(d['S'][0]); same=[j for j in range(1,n) if fl and form(d['S'][j])==fl and d['L'][j]!=d['L'][0]]
    if name=='A0 max-margin same-formula 4/4 (current)':
        c=[j for j in same if votes(d,j)==4]; return max(c,key=lambda j:agreed(d,j)) if c else None
    if name=='A1 rank2 any-formula 4/4':  return 1 if n>1 and votes(d,1)==4 else None
    if name=='A2 rank2 same-formula 4/4': return 1 if 1 in same and votes(d,1)==4 else None
    if name=='A3 rank2 any-formula 3/4':  return 1 if n>1 and votes(d,1)>=3 else None
    if name=='A4 max-margin same-formula top5 4/4':
        c=[j for j in same if j<5 and votes(d,j)==4]; return max(c,key=lambda j:agreed(d,j)) if c else None
    if name=='A5 nearest same-formula 4/4':
        c=[j for j in same if votes(d,j)==4]; return min(c) if c else None
RULES=['A0 max-margin same-formula 4/4 (current)','A1 rank2 any-formula 4/4','A2 rank2 same-formula 4/4','A3 rank2 any-formula 3/4',
       'A4 max-margin same-formula top5 4/4','A5 nearest same-formula 4/4']
for order in ('0.3','0.6','1.0'):
    D=lists(order); h=np.array([int(hashlib.md5(d['qk'].encode()).hexdigest(),16)%2 for d in D])
    base=np.array([rr(d['t']) for d in D])
    print(f'\n== order {order}: {len(D)} lists, truth r1 {sum(d["t"]==1 for d in D)} r2 {sum(d["t"]==2 for d in D)} base MRR {base.mean():.3f}')
    for nm in RULES:
        J=[rule(nm,d) for d in D]; f=np.array([j is not None for j in J])
        g=np.array([after(d,j)-rr(d['t']) if j is not None else 0. for d,j in zip(D,J)])
        jit=[]
        kind=[[j for j in range(1,len(d['L']))] for d in D]
        for _ in range(1000):
            idx=rng.choice(len(D),f.sum(),replace=False)
            jit.append(sum(after(D[i],(1 if 'rank2' in nm else rng.integers(1,len(D[i]['L']))))-rr(D[i]['t']) for i in idx))
        print(f'{nm:42s} fires {f.sum():3d} resc {(g>0).sum():2d} brk {(g<0).sum():2d} gain {g.sum():+5.2f} | halves {g[h==0].sum():+.2f}/{g[h==1].sum():+.2f} | jitter mean {np.mean(jit):+.2f} p95 {np.quantile(jit,.95):+.2f}')
