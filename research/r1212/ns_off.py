"""B task 2: ns = arm a with 3-of-4 neural votes (agreed = 2nd-smallest z gap) + cap 40, vs current A0 (4/4, cap 15).
Off-example lists: r5_scores_300/1000 + r8_tims_scores_300 (leak-free). Loader + proxy order copied from
research/r1210/r6/arm_a_off_mix.py: order = z(san) + a*neural z-sum + 0.6 noise (a .3/.6/1.0). 20 noise seeds per a.
Cap is modelled as a fraction: hidden cap 15 of ~400 molecules; fires sorted by metric like cell 41, keep top frac.
Controls: jitter (same fire count, random lists, random same-formula challenger), md5 halves."""
import pickle, hashlib, sys, numpy as np
sys.path.insert(0,'research/r1210/r6')
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula
RDLogger.DisableLog('rdApp.*')
W='analysis/deepseek/work/'
def fz(v):
    v=np.asarray(v,float); ok=np.isfinite(v); m=np.nanmean(v) if ok.any() else 0; v=np.where(ok,v,np.nan); s=np.nanstd(v)
    return (v-m)/s if s>0 else v*0
FC={}
def form(s):
    if s not in FC:
        m=Chem.MolFromSmiles(s); FC[s]=CalcMolFormula(m) if m else None
    return FC[s]
NN=('v10','v9','cp','v11')
ROWS=[r for f in ('r5_scores_300.pkl','r5_scores_1000.pkl','r8_tims_scores_300.pkl') for r in pickle.load(open(W+f,'rb'))['rows']]
ROWS=[r for r in ROWS if len(r['keys'])>=2 and r['qk'] in r['keys'] and all(np.isfinite(np.asarray(r[k],float)).any() for k in NN)]
def lists(a,rng):
    out=[]
    for r in ROWS:
        raw={k:np.asarray(r[k],float) for k in NN+('san',)}
        nz=sum(w*np.nan_to_num(fz(raw[k])) for k,w in zip(NN,(.48,.22,.16,.14)))
        sc=np.nan_to_num(fz(raw['san']))+a*nz+0.6*rng.normal(size=len(nz))
        o=np.argsort(-sc)[:25]
        L=[r['keys'][i] for i in o]; S=[r['smiles'][i] for i in o]
        out.append(dict(qk=r['qk'],L=L,S=S,Z=[fz(raw[k][o]) for k in NN],R=[raw[k][o] for k in NN],t=L.index(r['qk'])+1 if r['qk'] in L else 0))
    return out
def rr(t): return 1/t if t>=1 else 0.
def after(d,j):
    t=d['t']
    if t==0: return 0.
    if t==j+1: return 1.
    if t==1: return .5
    return rr(t+1) if t<j+1 else rr(t)
def nv(d,j): return sum(np.isfinite(d['R'][k][j]) and np.isfinite(d['R'][k][0]) and d['R'][k][j]>d['R'][k][0] for k in range(4))
def pick(d,need):
    fl=form(d['S'][0]); c=[]
    if not all(np.isfinite(d['R'][k][0]) for k in range(4)): return None
    for j in range(1,len(d['L'])):
        if not fl or form(d['S'][j])!=fl: continue
        if not all(np.isfinite(d['R'][k][j]) for k in range(4)) or nv(d,j)<need: continue
        g=sorted(d['Z'][k][j]-d['Z'][k][0] for k in range(4))
        m=g[0] if need==4 else g[1]
        if np.isfinite(m): c.append((m,j))
    return max(c) if c else None
def run(a,seed,frac_cap):
    rng=np.random.default_rng(seed); D=lists(a,rng); n=len(D)
    res={}
    for nm,need,cap in (('A0 4/4 cap15',4,15),('NS 3/4 cap40',3,40),('NS 3/4 cap15',3,15),('A0 4/4 cap40',4,40)):
        P=[(pick(d,need),i) for i,d in enumerate(D)]; P=[(p[0],p[1],i) for p,i in P if p]
        P.sort(reverse=True); k=int(round(cap/400*n*frac_cap)) if frac_cap else len(P); P=P[:k]
        g={i:after(D[i],j)-rr(D[i]['t']) for m,j,i in P}
        jit=[]
        for _ in range(300):
            idx=rng.choice(n,len(g),replace=False); s=0
            for i in idx:
                d=D[i]; fl=form(d['S'][0]); same=[j for j in range(1,len(d['L'])) if fl and form(d['S'][j])==fl] or list(range(1,len(d['L'])))
                s+=after(d,rng.choice(same))-rr(d['t'])
            jit.append(s)
        res[nm]=(len(g),sum(v>0 for v in g.values()),sum(v<0 for v in g.values()),sum(g.values()),np.quantile(jit,.95),
                 sum(v for i,v in g.items() if int(hashlib.md5(D[i]['qk'].encode()).hexdigest(),16)%2==0),
                 sum(v for i,v in g.items() if int(hashlib.md5(D[i]['qk'].encode()).hexdigest(),16)%2==1))
    return n,res
if __name__=='__main__':
    print('lists',len(ROWS))
    for frac in (None,):
        for a in (.3,.6,1.0):
            acc={}
            for seed in range(20):
                n,res=run(a,seed,frac)
                for k,v in res.items(): acc.setdefault(k,[]).append(v)
            print(f'\n== a={a} (mean over 20 noise seeds, no cap; cap ordering checked separately)')
            for k,v in acc.items():
                v=np.array(v); print(f'{k:14s} fires {v[:,0].mean():5.1f} resc {v[:,1].mean():4.1f} brk {v[:,2].mean():4.1f} gain {v[:,3].mean():+5.2f} [{np.quantile(v[:,3],.1):+.2f},{np.quantile(v[:,3],.9):+.2f}] jitter p95 {v[:,4].mean():+5.2f} halves {v[:,5].mean():+.2f}/{v[:,6].mean():+.2f}')
