"""Lens X descriptive: agreement patterns vs fused leader, challenger chosen p531-style
(argmax min neural margin). Panel proxies: neural = nn_ctrl_sc, nn_synth2, sb_sverse, sb_msnlib;
simulator = gl_ftA (stock sensitivity). Leader = z(nn_best_sc)+z(gl_ftA)+z(pop) on GL-covered 655.
Outcome W = challenger truth, L = leader truth. Split md5 fit/test AND pooled pattern table."""
import json, numpy as np, hashlib, collections
R=r"C:/Users/adity/Downloads/Enveda"; D=f"{R}/work/r1bench"
bench=json.load(open(f"{D}/bench_npc.json"))
def load(n): return json.load(open(f"{D}/{n}"))
gl_ft=load("scores_glacier_ftA_bench_npc.json"); gl_st=load("scores_glacier_stock_bench_npc.json")
nn_best=load("scores_neural_best_validation_model_npc.json"); nn_ctrl=load("scores_neural_control_npc.json")
nn_synth=load("scores_neural_synth_npc.json")
sb_sv=load("scores_neural_specbridge_sverse_npc.json"); sb_msn=load("scores_neural_specbridge_msnlib_npc.json")
def z(v):
    v=np.asarray(v,float); return (v-v.mean())/(v.std()+1e-9)
def half(mid): return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(),16)%2==0 else "test"
NEURAL=[("nn_ctrl",nn_ctrl,2),("nn_synth",nn_synth,2),("sb_sverse",sb_sv,0),("sb_msnlib",sb_msn,0)]
def nnval(d,m,c,idx):
    v=d.get(m["mid"],{}).get(c["key"]); return v[idx] if v else np.nan
rows=[]
for m in bench:
    gm=gl_ft.get(m["mid"]) or {}
    if not gm: continue
    s=nn_best.get(m["mid"])
    if not s: continue
    cs=[c for c in m["cands"] if c["key"] in s]
    if len(cs)<3 or not any(c["truth"] for c in cs): continue
    sc=np.array([s[c["key"]][2] for c in cs],float); pop=np.array([c["pop"] for c in cs],float)
    glv=np.array([gm.get(c["smiles"],np.nan) for c in cs],float)
    if not np.isfinite(glv).any(): continue
    glf=np.nan_to_num(glv,nan=np.nanmin(glv[np.isfinite(glv)]))
    y=np.array([int(c["truth"]) for c in cs]); keys=[c["key"] for c in cs]
    fused=z(sc)+z(glf)+z(pop); smis=[c["smiles"] for c in cs]
    order=sorted(range(len(cs)),key=lambda i:(-fused[i],smis[i]))
    L=order[0]
    # neural panel z
    Z=[]
    ok_all=True
    for name,d,idx in NEURAL:
        v=np.array([nnval(d,m,c,idx) for c in cs],float)
        if not np.isfinite(v).all(): ok_all=False; break
        Z.append(z(v))
    if not ok_all: continue
    Z=np.array(Z)  # 4 x n
    glz=z(glf); glz_st=None
    gms=gl_st.get(m["mid"]) or {}
    glst_v=np.array([gms.get(c["smiles"],np.nan) for c in cs],float)
    if np.isfinite(glst_v).any(): glz_st=z(np.nan_to_num(glst_v,nan=np.nanmin(glst_v[np.isfinite(glst_v)])))
    margins=Z-Z[:,L:L+1]  # 4 x n
    minm=margins.min(0)
    cand=[i for i in range(len(cs)) if i!=L and keys[i]!=keys[L]]
    if not cand: continue
    C=max(cand,key=lambda i:(minm[i],-order.index(i)))
    agree=tuple(int(margins[k,C]>0) for k in range(4))
    na=sum(agree)
    lib=float(np.max([s[c["key"]][0] for c in cs]))
    pos=all(sp.get("mode")=="positive" for sp in m["spectra"])
    rows.append(dict(mid=m["mid"],h=half(m["mid"]),Ltruth=int(y[L]==1),Ctruth=int(y[C]==1),
        na=na,agree=agree,gl_agree=int(glz[C]>glz[L]),glst_agree=(int(glz_st[C]>glz_st[L]) if glz_st is not None else None),
        minm=float(minm[C]), crank=order.index(C)+1, weak=int(lib<0.825 and pos), lib=lib))
print(f"population GL-covered, panel-finite: {len(rows)}  fit {sum(r['h']=='fit' for r in rows)} test {sum(r['h']=='test' for r in rows)}")
print(f"leader truth rate {np.mean([r['Ltruth'] for r in rows]):.3f}  challenger truth rate {np.mean([r['Ctruth'] for r in rows]):.3f}")
def tab(keyfn,label,sel=lambda r:True):
    print(f"\n-- {label} --")
    g=collections.defaultdict(list)
    for r in rows:
        if sel(r): g[keyfn(r)].append(r)
    for k in sorted(g,key=lambda x:str(x)):
        v=g[k]; W=sum(r['Ctruth'] for r in v); Ls=sum(r['Ltruth'] for r in v)
        prec=W/(W+Ls) if W+Ls else float('nan')
        print(f"  {str(k):38s} n={len(v):4d} W={W:3d} L={Ls:3d} neither={len(v)-W-Ls:4d} prec(W/(W+L))={prec:.2f}")
tab(lambda r:r['na'],"by #neural agree (of 4) with challenger over leader")
tab(lambda r:r['na'],"by #neural agree — TEST half only",lambda r:r['h']=='test')
tab(lambda r:r['na'],"by #neural agree — FIT half only",lambda r:r['h']=='fit')
# sole dissenter (na=3)
def sole_dis(r):
    if r['na']!=3: return None
    k=[i for i,a in enumerate(r['agree']) if a==0][0]; return NEURAL[k][0]
tab(sole_dis,"sole dissenter identity (na=3), pooled",lambda r:r['na']==3)
tab(sole_dis,"sole dissenter identity (na=3), FIT",lambda r:r['na']==3 and r['h']=='fit')
tab(sole_dis,"sole dissenter identity (na=3), TEST",lambda r:r['na']==3 and r['h']=='test')
# lone agreer (na=1)
def lone(r):
    if r['na']!=1: return None
    k=[i for i,a in enumerate(r['agree']) if a==1][0]; return NEURAL[k][0]
tab(lone,"lone agreer identity (na=1), pooled",lambda r:r['na']==1)
# simulator agreement x neural unanimity
tab(lambda r:(r['na']==4,r['gl_agree']),"neural unanimous x gl_ftA agrees challenger>leader")
tab(lambda r:(r['na']==4,r['gl_agree'],r['h']),"  split by half")
tab(lambda r:(r['na']>=3,r['gl_agree']),"neural >=3 x gl agrees")
# weak group split for unanimous
tab(lambda r:r['weak'],"weak(lib<0.825,pos) x na==4",lambda r:r['na']==4)
tab(lambda r:r['weak'],"weak x na==3",lambda r:r['na']==3)
# margin decile within na=4
sub=[r for r in rows if r['na']==4]
if sub:
    qs=np.quantile([r['minm'] for r in sub],[0,.25,.5,.75,1.0])
    print("\nna=4 min-margin quartiles:",np.round(qs,3).tolist())
    for qi in range(4):
        v=[r for r in sub if qs[qi]<=r['minm']<qs[qi+1] or (qi==3 and r['minm']==qs[4])]
        W=sum(r['Ctruth'] for r in v);Ls=sum(r['Ltruth'] for r in v)
        print(f"  Q{qi+1} n={len(v)} W={W} L={Ls} prec={W/(W+Ls) if W+Ls else float('nan'):.2f}")
json.dump(rows,open(f"{R}/analysis/deepseek/r5x_desc_rows.json","w"))
print("\nsaved rows")
