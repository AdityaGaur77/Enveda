import json
import pickle
from pathlib import Path

import pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
W = R / "analysis/deepseek/work"
clean = set(pd.read_parquet(W / "r5_clean150.parquet").key.astype(str))
ICE = json.loads((W / "brsig_ice_out.json").read_text(encoding="utf8"))
GL = json.loads((W / "brsig_gl_out.json").read_text(encoding="utf8"))
IN = json.loads((W / "brsig_ice_in_r5.json").read_text(encoding="utf8"))
print("clean", len(clean), "in ICE dict", len(clean & set(ICE)), "in GL dict", len(clean & set(GL)))
print("ice_in_r5 entries", len(IN), "mids in clean", len({str(m['mid']) for m in IN} & clean))
for nm in ("brsig_ice_out.json.meta.json", "brsig_ice_out.json.detail.pkl.meta.json"):
    p = W / nm
    if p.exists():
        meta = json.loads(p.read_text(encoding="utf8"))
        print("META", nm, {k: meta.get(k) for k in ("status", "n_mols", "n_mols_covered", "n_mols_scored", "n_cands", "n_scored")})
n_cand = [len(m["cands"]) for m in IN]
print("input cands per mol: min", min(n_cand), "max", max(n_cand), "median", sorted(n_cand)[len(n_cand) // 2])
# how many candidates per molecule got a score
sc = [sum(v is not None for v in ICE.get(str(m["mid"]), {}).values()) for m in IN]
print("scored per mol: zero", sum(x == 0 for x in sc), "min", min(sc), "median", sorted(sc)[len(sc) // 2], "max", max(sc))
# is the final top-25 (from the cache, if built) inside input cands?
for mode in ("nnpop", "san", "nnonly"):
    p = W / f"t13b_Q_{mode}.pkl"
    if p.exists():
        Q = pickle.load(open(p, "rb"))
        inmap = {str(m["mid"]): set(m["cands"]) for m in IN}
        miss = sum(1 for d in Q if inmap.get(d["qk"]) is not None and not set(d["S"]) <= inmap[d["qk"]])
        absent = sum(1 for d in Q if d["qk"] not in inmap)
        print(mode, "lists whose top25 is not a subset of the ICE input cands:", miss, "| mid absent from input:", absent)
    else:
        print(mode, "cache not ready")
