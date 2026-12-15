import pandas as pd, json
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for name in ["big_depth_windows.parquet", "big_depth_population.parquet", "big_depth_tims_spectra.parquet"]:
    p = W / name
    d = pd.read_parquet(p)
    print("=====", name, d.shape)
    print(d.dtypes.to_string())
    print(d.head(3).to_string()[:2000])
    print()

b = json.loads((W / "big_depth_bench.json").read_text())
print("bench type", type(b))
if isinstance(b, dict):
    print("keys", list(b)[:20])
    k0 = list(b)[0]
    print(k0, type(b[k0]))
    print(json.dumps(b[k0], indent=1)[:1500])
