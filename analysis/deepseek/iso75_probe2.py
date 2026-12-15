import pandas as pd, json
from pathlib import Path
R = Path(r"C:/Users/adity/Downloads/Enveda")
t = pd.read_parquet(R/"work/msgpt/sim0_test.parquet")
print("sim0_test shape", t.shape)
print(list(t.columns))
print(t.dtypes.to_string())
print(t.head(3).to_string()[:3000])
b = json.load(open(R/"work/r1bench/bench_npc.json"))
print("\nbench n", len(b))
m = b[0]
print("mol keys", list(m.keys()))
print({k: (type(v).__name__, (v if not isinstance(v, list) else len(v))) for k, v in m.items()})
print("\ncand0", m["cands"][0])
print("\nspectra0", m["spectra"][0])
