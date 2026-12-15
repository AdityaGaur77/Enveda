import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
W = R / "analysis/deepseek/work"
clean = set(pd.read_parquet(W / "r5_clean150.parquet").key.astype(str))
rows300 = {str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_300.pkl")["rows"]}
rows1000 = {str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_1000.pkl")["rows"]}
print("clean in 300", len(clean & set(rows300)), "in 1000", len(clean & set(rows1000)))
INP = {str(m["mid"]): [str(c) for c in m["cands"]] for m in json.loads((W / "brsig_ice_in_r5.json").read_text(encoding="utf8"))}
r = rows300[sorted(clean)[0]]
print("300 row n", len(r["keys"]), "smiles head", [str(s)[:30] for s in r["smiles"][:3]])
# is pool order already fused-sorted? check rank1 index
MODELS = ["v10", "v9", "cp", "v11"]
LAM = dict(v10=0.48, v9=0.22, cp=0.16, v11=0.14)
def z(v):
    v = np.asarray(v, float); m, s = np.nanmean(v), np.nanstd(v)
    return np.nan_to_num((v - m) / s) if s > 0 else np.zeros(len(v))
lead_idx = []
subset_ok = 0
for qk in sorted(clean):
    rr = rows300[qk]
    smis = [str(s) for s in rr["smiles"]]
    n = min(300, len(smis))
    fused = sum(LAM[m] * z(np.asarray(rr[m][:n], float)) for m in MODELS)
    order = np.argsort(-fused, kind="stable")[:25]
    top = [smis[i] for i in order]
    lead_idx.append(int(order[0]))
    if set(top) <= set(INP[qk]):
        subset_ok += 1
print("rank1 index distribution", pd.Series(lead_idx).value_counts().head(5).to_dict())
print("e300 top25 subset of INP cands:", subset_ok, "/", len(clean))
print("INP cands == pool prefix?", sum(1 for qk in clean if INP[qk] == [str(s) for s in rows300[qk]["smiles"]][:25]))
print("INP cands == e300 top25 (exact order)?", end=" ")
cnt = 0
for qk in sorted(clean):
    rr = rows300[qk]; smis = [str(s) for s in rr["smiles"]]; n = min(300, len(smis))
    fused = sum(LAM[m] * z(np.asarray(rr[m][:n], float)) for m in MODELS)
    top = [smis[i] for i in np.argsort(-fused, kind="stable")[:25]]
    cnt += top == INP[qk]
print(cnt, "/", len(clean))
print("INP cands == e300 top25 (as set)?", end=" ")
cnt = 0
for qk in sorted(clean):
    rr = rows300[qk]; smis = [str(s) for s in rr["smiles"]]; n = min(300, len(smis))
    fused = sum(LAM[m] * z(np.asarray(rr[m][:n], float)) for m in MODELS)
    top = [smis[i] for i in np.argsort(-fused, kind="stable")[:25]]
    cnt += set(top) == set(INP[qk])
print(cnt, "/", len(clean))
