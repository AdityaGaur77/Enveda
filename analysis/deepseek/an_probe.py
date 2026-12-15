from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "work"
# msgpt files
mp = W / "msgpt"
print("== msgpt")
if mp.exists():
    for p in sorted(mp.iterdir()):
        if p.name.startswith("sim"):
            print("  ", p.name, p.stat().st_size)
# rank rows pool
frames = []
for k in range(6):
    d = pd.read_parquet(W / f"out_v66-sim{k}" / "rank_rows.parquet")
    d["shard"] = k
    frames.append(d)
    t = pd.read_csv(W / f"out_v66-sim{k}" / "sim_truth.csv")
    print("shard", k, "rows", len(d), "molecules", d.mid.nunique(), "truth csv", t.shape,
          "cols", list(t.columns)[:8])
df = pd.concat(frames, ignore_index=True)
print("pooled rows", len(df), "molecules", df.mid.nunique())
print("final_rank max", df.final_rank.max(), "fused_rank max", df.fused_rank.max())
per = df.groupby("mid").agg(n=("final_rank", "size"), max_fr=("final_rank", "max"),
                            min_fr=("final_rank", "min"), truth=("is_truth", "sum"))
print(per.describe().to_string())
print("molecules with >=25 rows:", int((per.n >= 25).sum()))
print("truth rows with final_rank<=25:", int(((df.is_truth == 1) & (df.final_rank <= 25)).sum()))
print("truth rows total:", int((df.is_truth == 1).sum()))
print("truth final_rank histogram:", df[df.is_truth == 1].final_rank.value_counts().sort_index().head(30).to_dict())
print("dup smiles within molecule:", int(df.duplicated(["mid", "smiles"]).sum()))
