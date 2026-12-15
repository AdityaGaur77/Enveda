import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
for name in ["analog_var_neighbors_2ad.parquet", "an_cold_enveda_neighbors.parquet",
             "analog_neighbors.parquet", "analog_deployed_neighbors.parquet"]:
    p = W / name
    if not p.exists():
        continue
    df = pd.read_parquet(p)
    print("==", name, df.shape, list(df.columns))
    print(df.head(3).to_string()[:1000])
    if "modcos" in df:
        print(" max modcos per key quantiles", df.groupby("key").modcos.max().quantile([0, .5, 1]).to_dict())
    print()

a = pd.read_parquet(W / "an_slots_nb_warm.parquet")
print("an_slots per-key max modcos", a.groupby("key").modcos.max().quantile([0, .5, 1]).to_dict())
print("libkey == truth_metric rows", int((a.libkey == a.truth_metric).sum()))
print("truth in libkey", int(a.truth_metric.isin(set(a.libkey)).sum()))
