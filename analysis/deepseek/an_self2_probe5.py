import sys
import pandas as pd
import numpy as np
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"
sys.path.insert(0, str(R / "analysis/formulainj/_frozen/cells"))
from f47 import canonicalize_smiles_to_ik14

st = pd.concat([pd.read_csv(R / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
st["mid"] = st.mid.astype(str)
tm = {str(m): canonicalize_smiles_to_ik14(str(s)) for m, s in zip(st.mid, st.smiles)}
rk = pd.concat([pd.read_parquet(R / f"work/out_v66-sim{k}/rank_rows.parquet") for k in range(3)],
               ignore_index=True)
exact_ik = exact_met = 0
disagree = []
for mid, g in rk.groupby("mid"):
    mid = str(mid)
    if mid not in tm:
        continue
    g = g[(g.final_rank >= 1) & (g.final_rank <= 25)].sort_values("final_rank")
    rows = list(g.itertuples(index=False))
    t = tm[mid]
    ik_r1 = int(rows[0].is_truth) == 1 if rows else False
    met_r1 = canonicalize_smiles_to_ik14(str(rows[0].smiles)) == t if rows else False
    exact_ik += ik_r1
    exact_met += met_r1
    if ik_r1 != met_r1:
        disagree.append((mid, rows[0].smiles, rows[0].key, t, canonicalize_smiles_to_ik14(str(rows[0].smiles)), ik_r1, met_r1))
print("is_truth r1", exact_ik, "metric r1", exact_met, "disagree", len(disagree))
for x in disagree[:10]:
    print(x)
