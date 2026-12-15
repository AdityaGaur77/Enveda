import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
R = pd.read_csv(W / "series_measure_per_node.csv")
cols = [c for c in R.columns if c.startswith(("boost_", "tan_")) and c not in ("tan_oracle_nbr",)]
sub = R[["mid", "rank_base"] + cols]
long = sub.melt(id_vars=["mid", "rank_base"], var_name="arm", value_name="rank")
print("best rank reached by any non-oracle variant:", int(long["rank"].min()))
print(long.nsmallest(8, "rank").to_string(index=False))
print()
print("rows where a variant reached <= 25:", int((long["rank"] <= 25).sum()))
print("rows where a variant reached <= 5:", int((long["rank"] <= 5).sum()))
w = long[long["rank"] < long["rank_base"]]
print("total wins", len(w), "max improvement", int((w.rank_base - w["rank"]).max()))
print(w.nlargest(6, "rank_base").to_string(index=False))
