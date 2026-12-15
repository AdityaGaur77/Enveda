import pandas as pd, json
from pathlib import Path
W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for f in ["an_slots_nb_warm.parquet", "analog_var_neighbors_2ad.parquet", "an_cold_enveda_neighbors.parquet"]:
    df = pd.read_parquet(W / f)
    print(f, df.shape)
    print(df.head(3).to_string())
    print(df.dtypes.to_dict())
    print()
for f in ["an_hedge_a_warm.json", "an_hedge_a_cold.json", "an_hedge_b_warm.json"]:
    d = json.loads((W / f).read_text())
    print(f, "n", d.get("n"), "rows", len(d["rows"]))
    r = d["rows"][0]
    print({k: (v if not isinstance(v, list) else v[:6]) for k, v in r.items()})
    print()
