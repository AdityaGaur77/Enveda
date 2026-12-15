"""Print the AN-REVERSE summary from a saved per-candidate parquet."""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"
sys.path.insert(0, str(HERE))
from an_reverse import summarise  # noqa: E402

for tag, name in (("warm", "an_reverse_warm.parquet"), ("cold", "an_reverse_cold.parquet")):
    p = WORK / name
    if not p.exists():
        print(f"== {tag}: missing {name}")
        continue
    df = pd.read_parquet(p)
    res = summarise(df, 0.05)
    print(f"\n== {tag}")
    print("\n".join(res["lines"]))
    for v in ("rev_mean", "rev_t3", "rev_w"):
        print(f"  {v} rho_tt {res[v]['rho_tt']:+.3f}  swaps {res[v]['swaps']}")
