import pandas as pd, json
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
d = R / "work/out_v66-sim0"
for f in ("rank_rows.parquet", "eng1_rows.parquet"):
    p = d / f
    df = pd.read_parquet(p)
    print("==", f, df.shape)
    print(list(df.columns))
    print(df.head(3).to_string()[:1500])
    print()
# big depth bench rows
b = json.loads((R / "analysis/deepseek/work/big_depth_bench.json").read_text(encoding="utf-8"))
print("big_depth bench keys", list(b.keys()), "n", b["n_tasks"])
print("row0", json.dumps(b["rows"][0], indent=1)[:800])
f = json.loads((R / "analysis/deepseek/work/formula_bench.json").read_text(encoding="utf-8"))
print("formula bench keys", list(f.keys()))
print("row0", json.dumps(f["rows"][0], indent=1)[:1200])
