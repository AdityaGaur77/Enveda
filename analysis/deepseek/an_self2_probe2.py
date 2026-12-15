import json
import pandas as pd
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"

st = pd.concat([pd.read_csv(R / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
st["mid"] = st.mid.astype(str)
print("truth rows", len(st), "unique mid", st.mid.nunique(), "unique ik", st.ik.nunique(),
      "unique smiles", st.smiles.nunique())
vc = st.drop_duplicates("mid").ik.value_counts()
print("ik appearing >1:", vc[vc > 1].to_dict())
print("n dup mids", int((vc > 1).sum()), "rows in dup groups", int(vc[vc > 1].sum()))

d = json.loads((W / "an_hedge_b_warm.json").read_text())
rows = [r for r in d["rows"] if r.get("status") == "ok"]
print("dump rows", len(rows))
nc = pd.Series([r["n_cand"] for r in rows])
print("n_cand", nc.describe().round(1).to_dict())
print("n_new", pd.Series([r["n_new"] for r in rows]).value_counts().to_dict())
print("truth in base", sum(1 for r in rows if 1 <= r["truth_rank"] <= 25), "/", len(rows))
rk = pd.concat([pd.read_parquet(R / f"work/out_v66-sim{k}/rank_rows.parquet").assign(shard=k)
                for k in range(3)], ignore_index=True)
base_tr = {}
for mid, g in rk.groupby("mid"):
    gg = g[(g.final_rank >= 1) & (g.final_rank <= 25)].sort_values("final_rank")
    base_tr[str(mid)] = int(gg.is_truth.sum() > 0)
print("base truth present rows", sum(base_tr.values()), "/", len(base_tr))
