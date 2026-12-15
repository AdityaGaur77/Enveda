import pandas as pd
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
for f in ("work/msgpt/sim0_test.parquet", "work/msgpt/sim1_test.parquet", "work/msgpt/sim2_test.parquet"):
    p = R / f
    df = pd.read_parquet(p)
    print("==", f, df.shape)
    print(list(df.columns))
    print(df.head(2).to_string()[:800])
    if "molecule_id" in df.columns:
        print("molecules", df.molecule_id.nunique())
    print()
p = R / "analysis/deepseek/work/budget/sim_rank_rows.parquet"
df = pd.read_parquet(p)
print("== sim_rank_rows", df.shape)
print(list(df.columns))
print(df.head(3).to_string()[:1200])
print("mids", df.mid.nunique() if "mid" in df.columns else None)
p = R / "analysis/deepseek/work/budget/sim_truth.parquet"
df = pd.read_parquet(p)
print("== sim_truth", df.shape, list(df.columns))
print(df.head(3).to_string()[:1000])
