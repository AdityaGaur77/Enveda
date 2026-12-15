import pandas as pd, json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
H = ROOT / "work/hardbench"
for n in ["baseline_ranks.parquet", "bench_hard_mols.parquet"]:
    df = pd.read_parquet(H / n)
    print(n, df.shape, df.columns.tolist())
    print(df.head(3).to_string()[:1500])
    print()
d = pd.read_parquet(H / "bench_hard.parquet")
print("bench_hard", d.shape, d.columns.tolist())
print(d.head(2).to_string()[:1500])
print(json.loads((H/"baseline_report.json").read_text()).keys())
print(json.dumps(json.loads((H/"baseline_report.json").read_text()), indent=1)[:1500])
