"""Probe the artefacts this audit will re-run on (read-only)."""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"


def head(p, n=3):
    d = json.loads((W / p).read_text(encoding="utf-8"))
    print("\n==", p, type(d).__name__, list(d)[:12] if isinstance(d, dict) else len(d))
    if isinstance(d, dict) and "rows" in d:
        print(" n rows", len(d["rows"]), "keys", list(d["rows"][0]))
        r = d["rows"][0]
        for k in list(r)[:8]:
            v = r[k]
            print("  ", k, str(v)[:100])
    return d


for name in ["an_hedge_b_warm.json", "an_hedge_a_warm.json", "an_hedge_a_cold.json",
             "an_full_warm.json", "an_full_cold.json"]:
    try:
        head(name)
    except Exception as e:
        print("ERR", name, e)

nb = pd.read_parquet(W / "an_slots_nb_warm.parquet")
print("\n== an_slots_nb_warm", nb.shape, list(nb.columns))
print(nb.head(3).to_string())

rk = pd.read_parquet(ROOT / "work/out_v66-sim0/rank_rows.parquet")
print("\n== rank_rows", rk.shape, list(rk.columns))
print(rk.head(5).to_string())

st = pd.read_csv(ROOT / "work/out_v66-sim0/sim_truth.csv")
print("\n== sim_truth", st.shape, list(st.columns))
print(st.head(3).to_string())
