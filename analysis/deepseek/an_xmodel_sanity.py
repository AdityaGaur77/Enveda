"""AN-XMODEL sanity: score each family's OWN ordering (MRR@25, top-1) and check the SIM CFG."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = Path(__file__).parent / "work"

for k in range(3):
    mf = json.loads((ROOT / f"work/out_v66-sim{k}/run_manifest.json").read_text(encoding="utf-8"))
    cfg = mf.get("cfg") or mf
    keys = [x for x in cfg if any(t in x.upper() for t in
            ("LAM", "SHIELD", "ALPHA", "POP", "FUSE", "SIM", "KRR", "GL_", "ICE_"))]
    if k == 0:
        print("manifest top-level keys:", list(mf.keys())[:20])
    print(f"shard {k}:", {x: cfg[x] for x in keys})

rk = pd.concat([pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet") for k in range(3)],
               ignore_index=True)
ranks = {}
for k in range(3):
    sr = pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_ranks.csv")
    for r in sr.itertuples(index=False):
        ranks[str(r.mid)] = int(r.rank)

rows = []
for mid, g in rk.groupby("mid"):
    mid = str(mid)
    if mid not in ranks:
        continue
    t = g[g.is_truth == 1]
    tr = ranks[mid]
    vr = int(t.v_rank.iloc[0]) if len(t) else 0      # engine-1 rank of truth (99 = not in its 25)
    fr = int(t.fused_rank.iloc[0]) if len(t) else 0  # fused-list rank of truth
    rows.append(dict(mid=mid, tr=tr, vr=vr if vr <= 25 else 0, fr=fr if fr <= 25 else 0))
df = pd.DataFrame(rows)
print("\nn =", len(df))
for name, col in (("engine-1 own order", "vr"), ("fused order (RRF)", "fr"), ("final submitted", "tr")):
    rr = np.where(df[col] > 0, 1 / df[col], 0)
    print(f"{name:22s} MRR@25={rr.mean():.5f} top1={(df[col]==1).mean():.4f} inlist={(df[col]>0).mean():.4f}")

# engine-1 pick vs ship on fired rows: which family picked the SHIP candidate?
D = json.loads((W / "an_xmodel_bench.json").read_text(encoding="utf-8"))
fired = [r for r in D["rows"] if r["picks"]["e1"] and r["picks"]["e1"]["smiles"] != r["ship"][0]]
who = {}
for r in fired:
    tags = [f for f in ("e1", "e2", "pc", "gl") if r["picks"][f] and r["picks"][f]["smiles"] == r["ship"][0]]
    who["+".join(tags) or "none"] = who.get("".join(tags) or "none", 0) + 1
    who["+".join(tags) or "none"] = who["+".join(tags) or "none"]
print("\non engine-1-fired rows, who picked the SHIPPED rank-1 candidate:")
for t, c in sorted(who.items(), key=lambda kv: -kv[1]):
    print(f"  {t}: {c}")
