"""AN_ISO75 stage E: the same type counter on bench_npc rank-1 errors.

bench_npc = 1016 MassSpecGym-train-free NP molecules (clean for GLACIER). Fused rank =
z(neural forward score) + z(GLACIER ftA) + z(popularity), exactly as analysis/deepseek/
an_swap_main.py. A rank-1 error = the truth is not rank 1. The impostor is rank 1.
"""
import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, r"C:/Users/adity/Downloads/Enveda/analysis/deepseek")
from iso75_types import features, W  # noqa: E402

R = r"C:/Users/adity/Downloads/Enveda"
D = f"{R}/work/r1bench"


def z(v):
    v = np.asarray(v, float)
    return (v - v.mean()) / (v.std() + 1e-9)


bench = json.load(open(f"{D}/bench_npc.json"))
nn = json.load(open(f"{D}/scores_neural_best_validation_model_npc.json"))
gl = json.load(open(f"{D}/scores_glacier_ftA_bench_npc.json"))

rows, errs = [], []
for m in bench:
    s = nn.get(m["mid"])
    if not s:
        continue
    gm = gl.get(m["mid"]) or {}
    if not gm:
        continue
    cs = [c for c in m["cands"] if c["key"] in s]
    if len(cs) < 2 or not any(c["truth"] for c in cs):
        continue
    sc = np.array([s[c["key"]][2] for c in cs], float)
    pop = np.array([c["pop"] for c in cs], float)
    glv = np.array([gm.get(c["smiles"], np.nan) for c in cs], float)
    if not np.isfinite(glv).any():
        continue
    glf = np.nan_to_num(glv, nan=np.nanmin(glv[np.isfinite(glv)]))
    smis = [c["smiles"] for c in cs]
    truth_i = next(i for i, c in enumerate(cs) if c["truth"])
    fused = z(sc) + z(glf) + z(pop)
    order = sorted(range(len(cs)), key=lambda i: (-fused[i], smis[i]))
    r1 = order[0]
    rows.append(dict(mid=m["mid"], n=len(cs), r1=r1, truth_i=truth_i,
                     truth_at1=int(r1 == truth_i), t_smi=smis[truth_i], i_smi=smis[r1]))
    if r1 != truth_i:
        f = features(smis[truth_i], smis[r1])
        if f is None:
            continue
        f.update(mid=m["mid"], n=len(cs))
        errs.append(f)

e = pd.DataFrame(errs)
cov = pd.DataFrame(rows)
print(f"bench molecules with GL+neural+>=2 cands: {len(cov)} | rank-1 errors: {len(e)} "
      f"({len(e)/len(cov):.1%})")
print("\nTYPE COUNTS (mechanical rule, bench_npc rank-1 errors)")
print(e.type.value_counts().to_string())
print("\nshares")
print((e.type.value_counts(normalize=True) * 100).round(1).to_string())
print("\nformula same:", int(e.same_formula.sum()), "/", len(e),
      "| median T", round(float(e.get('mcs_frac').median()), 3) if len(e) else None)
print("ring-size multiset same:", int(e.same_ring_sizes.sum()), "/", len(e))

# judge mechanical labels for side-by-side
j = pd.read_csv(W / "iso75_types.csv")
print("\nJUDGE mechanical counts (n=75)")
print(j.type.value_counts().to_string())
print((j.type.value_counts(normalize=True) * 100).round(1).to_string())

e.to_csv(W / "bench_npc_types.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
print("\n-- 12 random rank-1 errors")
print(e.sample(12, random_state=0)[["mid", "same_formula", "mcs_frac", "same_ring_sizes",
                                     "n_sugar_t", "n_sugar_i", "type", "t_formula"]].to_string())
