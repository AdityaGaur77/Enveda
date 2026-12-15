"""Lens X arm test on bench_npc (primary, GL-covered 651 panel-finite; secondary blind 361).
Baseline fused = z(nn_best_sc)+z(gl_ftA)+z(pop) (project bench convention), leader = fused rank1.
Signals vs leader (per candidate c):
  ALL5  = min(4 neural margins, gl margin) clipped>=0   [cross-paradigm weakest link]
  ID    = min(3 neural margins excl sb_msnlib, gl margin) clipped>=0  [ignore weakest-proxy dissent]
  NEUR4 = min(4 neural margins) clipped>=0  [no simulator gate, comparison]
score = fused + lam*S ; GRID ideas3. lam fit-selected on md5 fit half (max fit dMRR).
Jitter: S -> N(0,1) per candidate, 200 draws, same grid & fit-selection, test distribution.
Blind secondary: baseline z(sc)+z(pop), pop = GL-uncovered panel-finite; signals NEUR4 / ID3(excl msnlib), no gl term.
Metric: tie-approx rank via argsort (continuous scores; ties negligible), MRR@25, paired bootstrap CI test."""
import json, numpy as np, hashlib, sys
sys.stdout.reconfigure(encoding="utf-8",errors="replace")
R=r"C:/Users/adity/Downloads/Enveda"; D=f"{R}/work/r1bench"
GRID=[0.0,0.05,0.1,0.2,0.3,0.5,0.8,1.2,2.0]
bench=json.load(open(f"{D}/bench_npc.json"))
def load(n): return json.load(open(f"{D}/{n}"))
gl_ft=load("scores_glacier_ftA_bench_npc.json")
nn_best=load("scores_neural_best_validation_model_npc.json"); nn_ctrl=load("scores_neural_control_npc.json")
nn_synth=load("scores_neural_synth_npc.json")
sb_sv=load("scores_neural_specbridge_sverse_npc.json"); sb_msn=load("scores_neural_specbridge_msnlib_npc.json")
def z(v):
    v=np.asarray(v,float); return (v-v.mean())/(v.std()+1e-9)
def half(mid): return int(hashlib.md5(str(mid).encode()).hexdigest(),16)%2==0  # True=fit
NEURAL=[("nn_ctrl",nn_ctrl,2),("nn_synth",nn_synth,2),("sb_sverse",sb_sv,0),("sb_msnlib",sb_msn,0)]
def nnval(d,m,c,idx):
    v=d.get(m["mid"],{}).get(c["key"]); return v[idx] if v else np.nan
def build(blind):
    mols=[]
    for m in bench:
        hasgl = m["mid"] in gl_ft and bool(gl_ft[m["mid"]])
        if blind==hasgl: continue  # blind pop: hasgl False
        s=nn_best.get(m["mid"])
        if not s: continue
        cs=[c for c in m["cands"] if c["key"] in s]
        if len(cs)<3 or not any(c["truth"] for c in cs): continue
        sc=np.array([s[c["key"]][2] for c in cs],float); pop=np.array([c["pop"] for c in cs],float)
        y=np.array([int(c["truth"]) for c in cs]); smis=[c["smiles"] for c in cs]
        Z=[]; ok=True
        for name,d,idx in NEURAL:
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
        L=int(np.argmax(fused))  # ties negligible; first max
        marg=Z-Z[:,L:L+1]
        sig={}
        sig["NEUR4"]=np.clip(marg.min(0),0,None)
        keep=[0,1,2]  # excl idx3 sb_msnlib
        sig["ID3"]=np.clip(marg[keep].min(0),0,None)
        if glz is not None:
            glm=glz-glz[L]
            sig["ALL5"]=np.clip(np.minimum(marg.min(0),glm),0,None)
            sig["ID3G"]=np.clip(np.minimum(marg[keep].min(0),glm),0,None)
        mols.append(dict(fused=fused,y=y,h=half(m["mid"]),sig=sig,L=L,yt=int(y[L])))
    return mols
def mrr25(s,y):
    o=np.argsort(-s,kind="stable"); pos=int(np.where(o==np.argmax(y))[0][0]) if y.sum() else 99
    # truth index: first truth cand
    ti=int(np.flatnonzero(y)[0]); rank=int(np.where(o==ti)[0][0])+1
    return 1.0/rank if rank<=25 else 0.0
def eval_sig(mols,name,rng_sig=None):
    base=np.array([mrr25(r["fused"],r["y"]) for r in mols])
    fit=np.array([r["h"] for r in mols])
    # per-mol delta matrix n x grid
    n=len(mols); dm=np.zeros((n,len(GRID)))
    for i,r in enumerate(mols):
        S=rng_sig(i,len(r["y"])) if rng_sig else r["sig"][name]
        Sz=z(S) if rng_sig is None and False else S  # signal raw scale (z-margin units); jitter uses N(0,1) raw
        for k,lam in enumerate(GRID):
            dm[i,k]=mrr25(r["fused"]+lam*Sz,r["y"])-base[i]
    fdm=dm[fit].mean(0); tdm=dm[~fit].mean(0)
    k=int(np.argmax(fdm))
    return dict(lam=GRID[k],fit=float(fdm[k]),test=float(tdm[k]),fitgrid=fdm.round(5).tolist(),testgrid=tdm.round(5).tolist(),dm_test=dm[~fit,k],base_test=float(base[~fit].mean()))
def boot(d,rng,nb=10000):
    d=np.asarray(d,float); idx=rng.integers(0,len(d),size=(nb,len(d))); b=d[idx].mean(1)
    return float(np.percentile(b,2.5)),float(np.percentile(b,97.5))
for blind in (False,True):
    mols=build(blind)
    names=["NEUR4","ID3"] if blind else ["NEUR4","ID3","ALL5","ID3G"]
    print(f"\n===== {'BLIND (no GL) secondary' if blind else 'COVERED primary'}: n={len(mols)} fit={sum(r['h'] for r in mols)} test={sum(not r['h'] for r in mols)} leader-truth={np.mean([r['yt'] for r in mols]):.3f} baseMRR={np.mean([mrr25(r['fused'],r['y']) for r in mols]):.4f} =====")
    for name in names:
        res=eval_sig(mols,name)
        rng=np.random.default_rng(0); lo,hi=boot(res["dm_test"],rng)
        # rank1 changes at chosen lam on test
        lam=res["lam"]; ch=0; W=0; Ls=0
        for r in [r for r in mols if not r["h"]]:
            s2=r["fused"]+lam*r["sig"][name]; top=int(np.argmax(s2))
            if top!=r["L"]:
                ch+=1
                if r["y"][top]==1: W+=1
                if r["y"][r["L"]]==1: Ls+=1
        print(f" {name:6s} lam*={lam:4.2f} fit {res['fit']:+.5f} test {res['test']:+.5f} CI[{lo:+.5f},{hi:+.5f}] baseTest {res['base_test']:.4f} rank1chg(test)={ch} W={W} L={Ls}")
        print(f"        fitgrid {res['fitgrid']}")
        print(f"        testgrid {res['testgrid']}")
        # jitter 200 draws
        rng=np.random.default_rng(1); jt=[]
        for rep in range(200):
            cache={}
            def rsig(i,nn,cache=cache,rng=rng):
                return rng.normal(size=nn)
            jr=eval_sig(mols,name,rng_sig=rsig); jt.append(jr["test"])
        jt=np.array(jt)
        print(f"        JITTER200 fit-selected test: mean {jt.mean():+.5f} p50 {np.percentile(jt,50):+.5f} p95 {np.percentile(jt,95):+.5f} max {jt.max():+.5f} share>=arm {(jt>=res['test']).mean():.3f}")
