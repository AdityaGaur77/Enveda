import pandas as pd, json
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
print(pd.read_csv(ROOT / "work/out_v66-sim0/sim_truth.csv").head().to_string())
st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{i}/sim_truth.csv") for i in range(6)])
print(st.shape, st.columns.tolist())
print(st.head(3).to_string())
print("unique keys", st.iloc[:, 0].nunique() if st.shape[1] else None)

pop = pd.read_parquet(W / "big_depth_population.parquet")
print("pop cols", pop.columns.tolist())
print(pop.head(2).to_string())
for c in pop.columns:
    if "key" in c.lower() or "smiles" in c.lower():
        print(c, pop[c].head(2).tolist())
