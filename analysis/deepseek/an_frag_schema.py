import json
from pathlib import Path

import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for name in ("analog_deployed_neighbors.parquet", "an_cold_enveda_neighbors.parquet", "an_cold2_neighbors.parquet"):
    p = W / name
    if not p.is_file():
        print(name, "MISSING")
        continue
    df = pd.read_parquet(p)
    print(name, df.shape, list(df.columns))
    print(df.head(2).to_string()[:600])
for name in ("big_depth_population.parquet", "big_depth_tims_spectra.parquet"):
    df = pd.read_parquet(W / name)
    print(name, df.shape, list(df.columns))
for name in ("an_cold/train_no_enveda.parquet", "an_cold/train_no_enveda_pluskal.parquet"):
    p = W / name
    print(name, p.is_file(), round(p.stat().st_size / 2**30, 2) if p.is_file() else "")
d = json.loads((W / "analog_deployed_w4.json").read_text())
print("w4 wall", d["wall_secs"], "n", d["n_tasks"], "pow", d["pow"])
print({k: round(v["mrr5"], 5) for k, v in d["metrics"].items()})
top = sorted(d["mrr5_merge"].items(), key=lambda kv: -kv[1])[:10]
print([(k, round(v, 5)) for k, v in top])
