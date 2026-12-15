"""Alt leaders mirroring p531 lock:
L2 = leader by z(sc)+z(pop) (GL/simulators never voted) over ALL 1016 panel-finite mols; challenger argmax min-neural-margin.
L3 = same L2 leader, challenger = fused(z(sc)+z(gl)+z(pop)) rank2 where GL exists (655).
Pattern tables pooled + fit/test for na."""
import json, numpy as np, hashlib, collections
R=r"C:/Users/adity/Downloads/Enveda"; D=f"{R}/work/r1bench"
bench=json.load(open(f"{D}/bench_npc.json"))
def load(n): return json.load(open(f"{D}/{n}"))
gl_ft=load("scores_glacier_ftA_bench_npc.json")
nn_best=load("scores_neural_best_validation_model_npc.json"); nn_ctrl=load("scores_neural_control_npc.json")
nn_synth=load("scores_neural_synth_npc.json")
sb_sv=load("scores_neural_specbridge_sverse_npc.json"); sb_msn=load("scores_neural_specbridge_msnlib_npc.json")
def z(v):
    v=np.asarray(v,float); return (v-v.mean())/(v.std()+1e-9)
def half(mid): return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(),16)%2==0 else "test"
NEURAL=[("nn_ctrl",nn_ctrl,2),("nn_synth",nn_synth,2),("sb_sverse",sb_sv,0),("sb_msnlib",sb_msn,0)]
def nnval(d,m,c,idx):
    v=d.get(m["mid"],{}).get(c["key"]); return v[idx] if v else np.nan
def run(leader_mode, chal_mode):
    rows=[]
    for m in bench:
        s=nn_best.get(m["mid"])
        if not s: continue
        cs=[c for c in m["cands"] if c["key"] in s]
        if len(cs)<3 or not any(c["truth"] for c in cs): continue
        sc=np.array([s[c["key"]][2] for c in cs],float); pop=np.array([c["pop"] for c in cs],float)
        gm=gl_ft.get(m["mid"]) or {}
        glv=np.array([gm.get(c["smiles"],np.nan) for c in cs],float)
        hasgl=np.isfinite(glv).any()
        glf=np.nan_to_num(glv,nan=np.nanmin(glv[np.isfinite(glv)])) if hasgl else np.zeros(len(cs))
        y=np.array([int(c["truth"]) for c in cs]); keys=[c["key"] for c in cs]; smis=[c["smiles"] for c in cs]
        fused_blind=z(sc)+z(pop)
        fused_full=z(sc)+z(glf)+z(pop) if hasgl else None
        leadscore=fused_blind
        orderL=sorted(range(len(cs)),key=lambda i:(-leadscore[i],smis[i])); L=orderL[0]
        Z=[]; ok=True
        for name,d,idx in NEURAL:
            v=np.array([nnval(d,m,c,idx) for c in cs],float)
            if not np.isfinite(v).all(): ok=False; break
            Z.append(z(v))
        if not ok: continue
        Z=np.array(Z); margins=Z-Z[:,L:L+1]; minm=margins.min(0)
        if chal_mode=="minmargin":
            cand=[i for i in range(len(cs)) if i!=L and keys[i]!=keys[L]]
            if not cand: continue
            C=max(cand,key=lambda i:minm[i])
        elif chal_mode=="fusedrank2":
            if fused_full is None: continue
            o=sorted(range(len(cs)),key=lambda i:(-fused_full[i],smis[i]))
            C=next((i for i in o if i!=L and keys[i]!=keys[L]),None)
            if C is None: continue
        agree=tuple(int(margins[k,C]>0) for k in range(4))
        glz=z(glf) if hasgl else None
        lib=float(np.max([s[c["key"]][0] for c in cs])); pos=all(sp.get("mode")=="positive" for sp in m["spectra"])
        rows.append(dict(h=half(m["mid"]),Lt=int(y[L]==1),Ct=int(y[C]==1),na=sum(agree),agree=agree,
            gl=(int(glz[C]>glz[L]) if glz is not None else None),minm=float(minm[C]),weak=int(lib<0.825 and pos),hasgl=int(hasgl)))
    print(f"\n=== leader=blind(zsc+zpop) chal={chal_mode}: n={len(rows)} Ltruth={np.mean([r['Lt'] for r in rows]):.3f} Ctruth={np.mean([r['Ct'] for r in rows]):.3f} ===")
    for hname,sel in [("pooled",lambda r:True),("fit",lambda r:r['h']=='fit'),("test",lambda r:r['h']=='test')]:
        g=collections.defaultdict(list)
        for r in rows:
            if sel(r): g[r['na']].append(r)
        print(f" [{hname}] "+" | ".join(f"na{k}:n={len(v)} W={sum(r['Ct'] for r in v)} L={sum(r['Lt'] for r in v)} prec={sum(r['Ct'] for r in v)/max(1,sum(r['Ct'] for r in v)+sum(r['Lt'] for r in v)):.2f}" for k,v in sorted(g.items())))
    # unanimous x gl (hasgl only)
    g=collections.defaultdict(list)
    for r in rows:
        if r['gl'] is not None: g[(r['na']==4,r['gl'])].append(r)
    for k,v in sorted(g.items()):
        W=sum(r['Ct'] for r in v);Ls=sum(r['Lt'] for r in v)
        print(f"  na4={k[0]} gl_agree={k[1]}: n={len(v)} W={W} L={Ls} prec={W/(W+Ls) if W+Ls else float('nan'):.2f}")
    # sole dissenter pooled + by half
    for hname,sel in [("pooled",lambda r:True),("fit",lambda r:r['h']=='fit'),("test",lambda r:r['h']=='test')]:
        g=collections.defaultdict(list)
        for r in rows:
            if sel(r) and r['na']==3:
                k=[i for i,a in enumerate(r['agree']) if a==0][0]; g[NEURAL[k][0]].append(r)
        print(f"  sole-dissenter [{hname}]: "+" | ".join(f"{k}:n={len(v)} W={sum(r['Ct'] for r in v)} L={sum(r['Lt'] for r in v)}" for k,v in sorted(g.items())))
    # weak x na4
    g=collections.defaultdict(list)
    for r in rows:
        if r['na']==4: g[r['weak']].append(r)
    for k,v in sorted(g.items()):
        W=sum(r['Ct'] for r in v);Ls=sum(r['Lt'] for r in v)
        print(f"  na4 weak={k}: n={len(v)} W={W} L={Ls} prec={W/(W+Ls) if W+Ls else float('nan'):.2f}")
    return rows
run("blind","minmargin")
run("blind","fusedrank2")
