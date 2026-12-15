"""SCRATCH 4 (an_calib): coverage checks — r2 kind, smile matching between merged list and rank_rows."""
import json
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"

d = json.load(open(W / "an_calib_b.json", encoding="utf-8"))
rows = d["rows"]
pop = [r for r in rows if r["status"] == "ok"]
print("r2 kind:", Counter(r["kinds"][1] if len(r["kinds"]) > 1 else "?" for r in pop))
print("r1 kind:", Counter(r["kinds"][0] if r["kinds"] else "?" for r in pop))
print("feats1 non-None:", sum(1 for r in pop if r.get("feats1")),
      "feats2 non-None:", sum(1 for r in pop if r.get("feats2")))

rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet") for k in range(3)],
               ignore_index=True)
rkmap = {}
for mid, g in rk.groupby("mid"):
    rkmap[str(mid)] = set(g.smiles.astype(str))
hit1 = sum(1 for r in pop if r["smiles25"][0] in rkmap.get(r["key"], set()))
hit2 = sum(1 for r in pop if len(r["smiles25"]) > 1 and r["smiles25"][1] in rkmap.get(r["key"], set()))
print("r1 smile found in rank_rows:", hit1, "/", len(pop), "| r2:", hit2)
miss = [r for r in pop if r["smiles25"][0] not in rkmap.get(r["key"], set())]
if miss:
    print("example r1 miss:", miss[0]["key"], repr(miss[0]["smiles25"][0])[:90])
    g = rk[rk.mid == miss[0]["key"]]
    print("  rank_rows r1:", repr(str(g[g.final_rank == 1].smiles.iloc[0]))[:90])

# how often is the truth at merged rank 3 and what is at rank 2 then
t3 = [r for r in pop if r["truth_rank"] == 3]
print("\ntruth@3 rows:", len(t3), "| their r2 kinds:", Counter(r["kinds"][1] for r in t3))
print("tan12 for truth@3 rows: median", sorted(r["tan12"] for r in t3)[len(t3)//2] if t3 else None)

# echo structure: is r2 a near-copy of r1 when truth@3
print("\nP(truth@3) overall:", len(t3) / len(pop))
echo3 = [r for r in pop if r["truth_rank"] == 3 and (r["tan12"] or 0) >= 0.55]
print("truth@3 with tan12>=0.55:", len(echo3))
