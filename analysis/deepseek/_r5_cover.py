import json
D="work/r1bench"
bench=json.load(open(f"{D}/bench_npc.json"))
files={
 "best":"scores_neural_best_validation_model_npc.json",
 "control":"scores_neural_control_npc.json",
 "fab":"scores_neural_final_model.json",
 "synth":"scores_neural_synth_npc.json",
 "sb_aro":"scores_neural_specbridge_msgym_aromatic_npc.json",
 "sb_kek":"scores_neural_specbridge_msgym_kekule_npc.json",
 "sb_msn":"scores_neural_specbridge_msnlib_npc.json",
 "sb_sve":"scores_neural_specbridge_sverse_npc.json",
 "gl_ftA":"scores_glacier_ftA_bench_npc.json",
 "gl_stk":"scores_glacier_stock_bench_npc.json",
}
data={k:json.load(open(f"{D}/{v}")) for k,v in files.items()}
counts={k:0 for k in files}
counts_sm={k:0 for k in files}
nb_smol=[]
for m in bench:
    mid=m["mid"]; keys=[c["key"] for c in m["cands"]]; smis=[c["smiles"] for c in m["cands"]]
    for k,d in data.items():
        v=d.get(mid)
        if not v: continue
        if all(x in v for x in keys): counts[k]+=1
        if all(x in v for x in smis): counts_sm[k]+=1
    ns=sum(1 for k,d in data.items() if d.get(mid) and all(x in d[mid] for x in keys))
    nb_smol.append(ns)
print("mols total",len(bench))
for k in files: print(f"{k:10s} covers all keys {counts[k]:4d}  all smiles {counts_sm[k]:4d}")
import numpy as np
nb=np.array(nb_smol)
print("scorers-per-mol histogram",np.bincount(nb))
print("mols with >=3 scorers",(nb>=3).sum(),">=4",(nb>=4).sum(),">=5",(nb>=5).sum())
