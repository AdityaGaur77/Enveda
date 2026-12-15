import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = ROOT / "analysis/deepseek/work/an_self2"
sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
from f47 import canonicalize_smiles_to_ik14  # noqa: E402

ev = json.loads((OUT / "eval.json").read_text())
T = pd.DataFrame(ev["table"])
sub = T[(T["src"] == "train+pseudo") & (T["gate"] != "none")]
print("max fired_full over gated train+pseudo arms:", int(sub["fired_full"].max()))
print("max fired_full over all train+pseudo arms:", int(T[T["src"] == "train+pseudo"]["fired_full"].max()))

mech = pd.read_parquet(OUT / "mechanism.parquet")
meta = pd.read_parquet(OUT / "meta.parquet").set_index("key")
rows = []
for k in mech[mech.twins > 0].key:
    tm = canonicalize_smiles_to_ik14(str(meta.loc[k, "truth_smiles"]))
    br = 0
    for i, s in enumerate(meta.loc[k, "base_smiles"], 1):
        if canonicalize_smiles_to_ik14(str(s)) == tm:
            br = i
            break
    rows.append((k, br))
d = pd.DataFrame(rows, columns=["key", "base_rank"])
print("twin rows", len(d), "base_rank distribution", d.base_rank.value_counts().to_dict())
print(d[d.base_rank != 1].to_string(index=False))
