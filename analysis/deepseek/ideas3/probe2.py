import json, sys, collections, hashlib
import numpy as np
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = "C:/Users/adity/Downloads/Enveda"
b = json.load(open(f"{ROOT}/work/r1bench/bench_npc.json"))

print("src", collections.Counter(c["src"] for m in b for c in m["cands"]).most_common())
print("lib", collections.Counter(m["lib"] for m in b).most_common())
print("spectra count", collections.Counter(len(m["spectra"]) for m in b).most_common())
print("adduct", collections.Counter(s["adduct"] for m in b for s in m["spectra"]).most_common(12))
print("mode", collections.Counter(s["mode"] for m in b for s in m["spectra"]).most_common())
print("instrument", collections.Counter(s["instrument"] for m in b for s in m["spectra"]).most_common(8))
print("ce sample", b[0]["spectra"][0].get("ce_ev"))
print("ce type", collections.Counter(type(s.get("ce_ev")).__name__ for m in b for s in m["spectra"]).most_common())
print("peaks per spec", np.percentile([len(s["mz"]) for m in b for s in m["spectra"]], [0,25,50,75,100]))
print("truth pop pct", np.percentile([c["pop"] for m in b for c in m["cands"] if c["truth"]], [10,25,50,75,90]).round(2))
print("rival pop pct", np.percentile([c["pop"] for m in b for c in m["cands"] if not c["truth"]], [10,25,50,75,90]).round(2))

# baseline composite as an_swap: z(sc)+z(gl)+z(pop) on GL-covered, and z(sc)+z(pop) on all
nn = json.load(open(f"{ROOT}/work/r1bench/scores_neural_best_validation_model_npc.json"))
gl = json.load(open(f"{ROOT}/work/r1bench/scores_glacier_ftA_bench_npc.json"))

def z(v):
    v = np.asarray(v, float); return (v-v.mean())/(v.std()+1e-9)
def half(mid): return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(),16)%2==0 else "test"
def tie_mrr(s, y):
    s=np.asarray(s,float); order=np.argsort(-s,kind="mergesort"); ranks=np.empty(len(s)); i=0
    while i<len(s):
        j=i
        while j+1<len(s) and s[order[j+1]]==s[order[i]]: j+=1
        ranks[order[i:j+1]]=(i+1+j+1)/2.0; i=j+1
    t=np.where(np.asarray(y)==1)[0]
    return 0.0 if len(t)==0 else 1.0/ranks[t[0]]

for usegl in (False, True):
    base=[]; halves=[]
    for m in b:
        s=nn.get(m["mid"])
        if not s: continue
        gm=gl.get(m["mid"]) or {}
        if usegl and not gm: continue
        cs=[c for c in m["cands"] if c["key"] in s]
        if len(cs)<2 or not any(c["truth"] for c in cs): continue
        sc=np.array([s[c["key"]][2] for c in cs],float)
        pop=np.array([c["pop"] for c in cs],float)
        fused=z(sc)+z(pop)
        if usegl:
            glv=np.array([gm.get(c["smiles"],np.nan) for c in cs],float)
            if not np.isfinite(glv).any(): continue
            glf=np.nan_to_num(glv,nan=np.nanmin(glv[np.isfinite(glv)]))
            fused=fused+z(glf)
        y=np.array([int(c["truth"]) for c in cs])
        base.append(tie_mrr(fused,y)); halves.append(half(m["mid"]))
    print(("GL" if usegl else "noGL"), "n",len(base),"MRR",round(np.mean(base),5),
          "fit",round(np.mean([v for v,h in zip(base,halves) if h=="fit"]),5),
          "test",round(np.mean([v for v,h in zip(base,halves) if h=="test"]),5),
          "zero",sum(v==0 for v in base))
