from pathlib import Path

import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\work")
frames = []
for k in range(6):
    d = pd.read_parquet(W / f"out_v66-sim{k}" / "rank_rows.parquet")
    d["shard"] = k
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
t25 = df[df.final_rank <= 25]
per = t25.groupby("mid").size()
print("rows with fr<=25:", len(t25), "molecules:", per.size)
print(per.value_counts().sort_index().to_dict())
print("molecules with 25 rows:", int((per == 25).sum()))
# what are the missing final_rank values within top25?
for mid, g in list(t25.groupby("mid"))[:3]:
    print(mid, sorted(g.final_rank.tolist())[:30])
# distribution of max fused_rank among rows with fr<=25
print("max fused_rank among fr<=25:", t25.fused_rank.max())
print(t25.fused_rank.describe().to_string())
# are there rows with fused_rank>40 at all?
print("fused_rank>40 rows:", int((df.fused_rank > 40).sum()))
print("final_rank values:", sorted(df.final_rank.unique())[:12], "...")
# check truth identity: sim_truth ik vs row key
t = pd.concat([pd.read_csv(W / f"out_v66-sim{k}" / "sim_truth.csv") for k in range(6)], ignore_index=True)
print("truth csv rows", len(t), "unique mid", t.mid.nunique())
tr = df[df.is_truth == 1][["mid", "key", "smiles"]]
m = tr.merge(t[["mid", "ik", "key", "smiles"]], on="mid", how="outer", suffixes=("_row", "_csv"))
print("truth match key:", int((m.key_row == m.key_csv).sum()), "of", len(m))
print("truth ik==key (row):", int((m.ik == m.key_row).sum()), "of", len(m))
