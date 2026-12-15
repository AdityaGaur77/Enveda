import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{i}/sim_truth.csv") for i in range(6)])
sim = set(st.ik.astype(str))
pop = pd.read_parquet(W / "big_depth_population.parquet")
bd = set(pop.key.astype(str))
print("sim", len(sim), "bd", len(bd), "overlap", len(sim & bd))
print(sorted(sim & bd)[:20])

# analog bench json rows
j = __import__("json").loads((W / "analog_deployed_w4.json").read_text())
print(j.keys())
rows = pd.DataFrame(j["rows"])
print(rows.shape, rows.columns.tolist())
print(rows.head(2).to_string())
print("rows keys overlap sim", len(set(rows.key) & sim), "of", len(rows))
