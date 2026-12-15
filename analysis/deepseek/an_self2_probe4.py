import json
import pandas as pd
import numpy as np
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"
d = json.loads((W / "an_hedge_b_warm.json").read_text())
rows = [r for r in d["rows"] if r.get("status") == "ok"]
rk = pd.concat([pd.read_parquet(R / f"work/out_v66-sim{k}/rank_rows.parquet") for k in range(3)],
               ignore_index=True)
base_rank = {}
for mid, g in rk.groupby("mid"):
    g = g[(g.final_rank >= 1) & (g.final_rank <= 25)].sort_values("final_rank")
    tr = 0
    for i, t in enumerate(g.is_truth.tolist(), 1):
        if int(t) == 1:
            tr = i
            break
    base_rank[str(mid)] = tr
print("base truth rank", pd.Series(base_rank).value_counts().sort_index().to_dict())

POS = (2, 4, 6, 8, 10)


def shifted(r):
    if r == 0:
        return 0
    out = 0
    bi = 0
    # count base elements before truth in merged order
    merged = []
    ni = 0
    for rank in range(1, 60):
        if ni < len(POS) and rank in POS:
            merged.append(("new", ni)); ni += 1
        else:
            merged.append(("base", bi)); bi += 1
            if bi == r:
                break
    return merged.index(("base", r - 1)) + 1


diff = []
for r in rows:
    k = str(r["key"])
    br = base_rank.get(k, 0)
    exp = shifted(br)
    got = int(r["truth_rank"])
    diff.append((k, br, exp, got, got - exp))
df = pd.DataFrame(diff, columns=["key", "base_rank", "expected", "got", "delta"])
print("shipped vs shifted-base agreement", (df.delta == 0).sum(), "/", len(df))
print("promotions (got<exp):")
print(df[df.delta < 0].to_string())
print("demotions (got>exp):")
print(df[df.delta > 0].head(20).to_string())
print("mrr ship", np.mean([1 / x if 1 <= x <= 25 else 0 for x in df.got]))
print("mrr shifted", np.mean([1 / x if 1 <= x <= 25 else 0 for x in df.expected]))
