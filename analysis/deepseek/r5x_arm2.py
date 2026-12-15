"""Lens X arms v2 (vectorized). bench_npc covered(651)/blind(361).
score=fused+lam*z_withinmol(S); S vs fused-leader margins, clipped>=0:
 NEUR4=min4 neural, ID3=min3 excl sb_msnlib, ALL5=min(min4,gl), ID3G=min(min3,gl).
Jitter: z(N(0,1)) per cand, 200 draws/population, same GRID, fit-selected lam.
MRR@25 tie-averaged via counts: rank=1+#{s>st}+0.5(#{s==st}-1)."""
import json, numpy as np, hashlib, sys
sys.stdout.reconfigure(encoding="utf-8",errors="replace")
R=r"C:/Users/adity/Downloads/Enveda"; D=f"{R}/work/r1bench"
GRID=np.array([0.0,0.05,0.1,0.2,0.3,0.5,0.8,1.2,2.0])
bench=json.load(open(f"{D}/bench_npc.json"))
def load(n): return json.load(open(f"{D}/{n}"))
gl_ft=load("scores_glacier_ftA_bench_npc.json")
nn_best=load("scores_neural_best_validation_model_npc.json"); nn_ctrl=load("scores_neural_control_npc.json")
nn_synth=load("scores_neural_synth_npc.json")
sb_sv=load("scores_neural_specbridge_sverse_npc.json"); sb_msn=load("scores_neural_specbridge_msnlib_npc.json")
def z(v):
    v=np.asarray(v,float); return (v-v.mean())/(v.std()+1e-9)
def half(mid): return int(hashlib.md5(str(mid).encode()).hexdigest(),16)%2==0
NEURAL=[(nn_ctrl,2),(nn_synth,2),(sb_sv,0),(sb_msn,0)]
def nnval(d,m,c,idx):
    v=d.get(m["mid"],{}).get(c["key"]); return v[idx] if v else np.nan
def build(blind):
    F=[];Y=[];H=[];SIG={};Llist=[]
    sig_all=[]
    for m in bench:
        hasgl=m["mid"] in gl_ft and bool(gl_ft[m["mid"]])
        if blind==hasgl: continue
        s=nn_best.get(m["mid"])
        if not s: continue
        cs=[c for c in m["cands"] if c["key"] in s]
        if len(cs)<3 or not any(c["truth"] for c in cs): continue
        sc=np.array([s[c["key"]][2] for c in cs],float); pop=np.array([c["pop"] for c in cs],float)
        y=np.array([int(c["truth"]) for c in cs])
        Z=[]; ok=True
        for d,idx in NEURAL:
            v=np.array([nnval(d,m,c,idx) for c in cs],float)
            if not np.isfinite(v).all(): ok=False; break
            Z.append(z(v))
        if not ok: continue
        Z=np.array(Z)
        if blind:
            fused=z(sc)+z(pop); glz=None
        else:
            glv=np.array([(gl_ft.get(m["mid"]) or {}).get(c["smiles"],np.nan) for c in cs],float)
            if not np.isfinite(glv).any(): continue
            glf=np.nan_to_num(glv,nan=np.nanmin(glv[np.isfinite(glv)]))
            fused=z(sc)+z(glf)+z(pop); glz=z(glf)
        L=int(np.argmax(fused))
        marg=Z-Z[:,L:L+1]
        d=dict(NEUR4=np.clip(marg.min(0),0,None),ID3=np.clip(marg[[0,1,2]].min(0),0,None))
        if glz is not None:
            glm=glz-glz[L]
            d["ALL5"]=np.clip(np.minimum(marg.min(0),glm),0,None)
            d["ID3G"]=np.clip(np.minimum(marg[[0,1,2]].min(0),glm),0,None)
        sig_all.append(d); F.append((fused,y)); Y.append(y); H.append(half(m["mid"])); Llist.append(L)
    n=len(F); nmax=max(len(f[0]) for f in F)
    Fm=np.full((n,nmax),-1e9); Ym=np.zeros((n,nmax)); Mm=np.zeros((n,nmax),bool)
    for i,(f,y) in enumerate(F):
        Fm[i,:len(f)]=f; Ym[i,:len(y)]=y; Mm[i,:len(f)]=True
    Sm={}
    for k in sig_all[0]:
        A=np.zeros((n,nmax))
        for i,d in enumerate(sig_all): A[i,:len(d[k])]=d[k]
        # z within mol over valid cands
        mu=np.where(Mm,A,0).sum(1)/Mm.sum(1); A2=np.where(Mm,A-mu[:,None],0)
        sd=np.sqrt((A2**2).sum(1)/Mm.sum(1))+1e-9
        Sm[k]=np.where(Mm,A2/sd[:,None],0)
    ti=np.array([int(np.flatnonzero(y)[0]) for y in Y])
    return Fm,Ym,Mm,np.array(H),Sm,ti,np.array(Llist)
def dMRR(Fm,Ym,Mm,H,ti,S):
    # returns mean delta fit/test per lam + test delta at argmax fit
    n=Fm.shape[0]; rows=np.arange(n)
    def mrr_of(scores):
        st=scores[rows,ti]
        gt=((scores>st[:,None])&Mm).sum(1); eq=((scores==st[:,None])&Mm).sum(1)-1
        rank=1+gt+0.5*eq
        return np.where(rank<=25,1.0/rank,0.0)
    base=mrr_of(Fm)
    fitd=[];testd=[];alld=[]
    for lam in GRID:
        dd=mrr_of(Fm+lam*S)-base
        fitd.append(dd[H].mean()); testd.append(dd[~H].mean()); alld.append(dd)
    fitd=np.array(fitd); k=int(np.argmax(fitd))
    return dict(lam=float(GRID[k]),fit=float(fitd[k]),test=float(testd[k]),fitgrid=fitd,testgrid=np.array(testd),dtest=alld[k][~H],base_test=float(base[~H].mean()),base_fit=float(base[H].mean()))
def boot(d,rng,nb=10000):
    idx=rng.integers(0,len(d),size=(nb,len(d))); b=d[idx].mean(1)
    return float(np.percentile(b,2.5)),float(np.percentile(b,97.5))
out={}
for blind in (False,True):
    Fm,Ym,Mm,H,Sm,ti,Ll=build(blind)
    tag="blind" if blind else "covered"
    print(f"\n===== {tag}: n={len(H)} fit={H.sum()} test={(~H).sum()} =====")
    # shared jitter 200 draws
    rng=np.random.default_rng(1); jt=[]
    for rep in range(200):
        J=rng.normal(size=Fm.shape)
        mu=np.where(Mm,J,0).sum(1)/Mm.sum(1); J=np.where(Mm,J-mu[:,None],0)
        sd=np.sqrt((J**2).sum(1)/Mm.sum(1))+1e-9; J=np.where(Mm,J/sd[:,None],0)
        jt.append(dMRR(Fm,Ym,Mm,H,ti,J)["test"])
    jt=np.array(jt)
    print(f" JITTER200 fit-selected test: mean {jt.mean():+.5f} p50 {np.percentile(jt,50):+.5f} p95 {np.percentile(jt,95):+.5f} max {jt.max():+.5f}")
    out[tag]=dict(jitter_mean=float(jt.mean()),jitter_p95=float(np.percentile(jt,95)),jitter_max=float(jt.max()),arms={})
    names=["NEUR4","ID3"] if blind else ["NEUR4","ID3","ALL5","ID3G"]
    for name in names:
        r=dMRR(Fm,Ym,Mm,H,ti,Sm[name])
        lo,hi=boot(r["dtest"],np.random.default_rng(0))
        # rank1 changes test at lam*
        lam=r["lam"]; S=Sm[name]; top=np.argmax(Fm+lam*S,axis=1)
        ch=int(((top!=Ll)&(~H)).sum())
        W=int(((top!=Ll)&(~H)&(Ym[np.arange(len(H)),top]==1)).sum())
        Ls=int(((top!=Ll)&(~H)&(Ym[np.arange(len(H)),Ll]==1)).sum())
        print(f" {name:6s} lam*={lam:4.2f} base(test)={r['base_test']:.4f} fit {r['fit']:+.5f} test {r['test']:+.5f} CI[{lo:+.5f},{hi:+.5f}] rank1chg={ch} W={W} L={Ls} shareJit>=arm {(jt>=r['test']).mean():.3f}")
        print(f"        fitgrid {np.round(r['fitgrid'],5).tolist()}")
        print(f"        testgrid {np.round(r['testgrid'],5).tolist()}")
        out[tag]["arms"][name]=dict(lam=lam,fit=r["fit"],test=r["test"],lo=lo,hi=hi,W=W,L=Ls,chg=ch,base_test=r["base_test"])
json.dump(out,open(f"{R}/analysis/deepseek/r5x_arm2.json","w"),indent=1)
print("\nsaved r5x_arm2.json")
