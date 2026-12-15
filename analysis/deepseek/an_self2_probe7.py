import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
OUT = W / "an_self2"
sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
from f47 import canonicalize_smiles_to_ik14  # noqa: E402

mech = pd.read_parquet(OUT / "mechanism.parquet")
meta = pd.read_parquet(OUT / "meta.parquet").set_index("key")
ranks = pd.read_parquet(OUT / "ranks.parquet")
br = {}
for k in mech.key:
    tm = canonicalize_smiles_to_ik14(str(meta.loc[k, "truth_smiles"]))
    r = 0
    for i, s in enumerate(meta.loc[k, "base_smiles"], 1):
        if canonicalize_smiles_to_ik14(str(s)) == tm:
            r = i
            break
    br[k] = r
mech["base_rank"] = mech.key.map(br)
mech["ship"] = mech.key.map(ranks["train|max|allow|t0.00|none0.00"])
mech["pseudo"] = mech.key.map(ranks["train+pseudo|max|allow|t0.50|none0.00"])
mech["sum"] = mech.key.map(ranks["train|sum|allow|t0.00|none0.00"])
w = mech[mech.twins > 0].sort_values("base_rank")
print(w[["key", "base_rank", "twins", "twin_rank_train", "twin_rank_pseudo", "twin_rank_sum",
         "ship", "pseudo", "sum"]].to_string(index=False))
print("\nrows with twin in train top5 and base rank !=1:")
print(w[(w.twin_rank_train <= 5) & (w.base_rank != 1)].to_string(index=False))
