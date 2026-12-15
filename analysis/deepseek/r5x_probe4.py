import json, numpy as np, hashlib
R=r"C:/Users/adity/Downloads/Enveda"; D=f"{R}/work/r1bench"
bench=json.load(open(f"{D}/bench_npc.json"))
def load(n): return json.load(open(f"{D}/{n}"))
gl_ft=load("scores_glacier_ftA_bench_npc.json"); gl_st=load("scores_glacier_stock_bench_npc.json")
nn_best=load("scores_neural_best_validation_model_npc.json"); nn_ctrl=load("scores_neural_control_npc.json")
nn_synth=load("scores_neural_synth_npc.json")
sb={t:load(f"scores_neural_specbridge_{t}_npc.json") for t in ["msgym_aromatic","msgym_kekule","msnlib","sverse"]}
def z(v):
    v=np.asarray(v,float); return (v-v.mean())/(v.std()+1e-9)
def mrr25(s,y):
    s=np.asarray(s,float); o=np.argsort(-s,kind="mergesort"); r=np.empty(len(s)); i=0
    while i<len(s):
        j=i
        while j+1<len(s) and s[o[j+1]]==s[o[i]]: j+=1
        r[o[i:j+1]]=(i+1+j+1)/2; i=j+1
    t=np.where(np.asarray(y)==1)[0]; rr=r[t[0]]
    return 0.0 if rr>25 else 1.0/rr
scorers={}
def get_gl(d,m,c): return d.get(m["mid"],{}).get(c["smiles"],np.nan)
def get_nn(d,m,c,idx): 
    v=d.get(m["mid"],{}).get(c["key"]); return v[idx] if v else np.nan
for name,fn in [("gl_ftA",lambda m,c:get_gl(gl_ft,m,c)),("gl_stock",lambda m,c:get_gl(gl_st,m,c)),
 ("nn_best_sc",lambda m,c:get_nn(nn_best,m,c,2)),("nn_best_cos",lambda m,c:get_nn(nn_best,m,c,0)),
 ("nn_ctrl_sc",lambda m,c:get_nn(nn_ctrl,m,c,2)),("nn_synth0",lambda m,c:get_nn(nn_synth,m,c,0)),
 ("nn_synth2",lambda m,c:get_nn(nn_synth,m,c,2)),
 ("sb_msgym_arom",lambda m,c:get_nn(sb["msgym_aromatic"],m,c,0)),("sb_msgym_kek",lambda m,c:get_nn(sb["msgym_kekule"],m,c,0)),
 ("sb_msnlib",lambda m,c:get_nn(sb["msnlib"],m,c,0)),("sb_sverse",lambda m,c:get_nn(sb["sverse"],m,c,0))]:
    scorers[name]=fn
rows=list(scorers)
# coverage + standalone MRR over mols where scorer covers >=2 cands incl truth
Z={n:[] for n in rows}
for name,fn in scorers.items():
    cov=0; mrrs=[]
    for m in bench:
        vals=np.array([fn(m,c) for c in m["cands"]],float); y=np.array([c["truth"] for c in m["cands"]],int)
        ok=np.isfinite(vals)
        if ok.sum()>=2 and y[ok].any():
            cov+=1; mrrs.append(mrr25(np.where(ok,vals,-1e9),y))
            Z[name].append(z(np.nan_to_num(vals,nan=np.nanmean(vals[ok]))))
    print(f"{name:15s} cov {cov:4d}/1016  standaloneMRR {np.mean(mrrs):.4f}")
# pairwise corr of within-mol z (common mols: use flattened aligned by bench order where both fully finite)
print("\npairwise within-mol-z correlations (flattened, both finite):")
import itertools
for a,b in itertools.combinations(rows,2):
    xa=[];xb=[]
    for m in bench:
        va=np.array([scorers[a](m,c) for c in m["cands"]],float); vb=np.array([scorers[b](m,c) for c in m["cands"]],float)
        ok=np.isfinite(va)&np.isfinite(vb)
        if ok.sum()>=2:
            xa.append(z(va[ok])); xb.append(z(vb[ok]))
    if xa:
        xa=np.concatenate(xa);xb=np.concatenate(xb)
        print(f" {a:15s} vs {b:15s} r={np.corrcoef(xa,xb)[0,1]:+.3f}  npts={len(xa)}")
# candidate counts / formula check
nc=[len(m["cands"]) for m in bench]
print("\ncands per mol: min/med/max", min(nc), int(np.median(nc)), max(nc))
print("spectra modes:", {md:sum(1 for m in bench for s in m['spectra'] if s.get('mode')==md) for md in ['positive','negative']})
print("multi-spectra mols:", sum(len(m['spectra'])>1 for m in bench))
