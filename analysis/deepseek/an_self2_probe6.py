import json
from pathlib import Path
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
OUT = W / "an_self2"
ev = json.loads((OUT / "eval.json").read_text())
T = pd.DataFrame(ev["table"])
cfg = pd.read_parquet(OUT / "configs.parquet").set_index("id")
show = T[(T["src"] == "train+pseudo") & (T["label"] == "allow") & (T["gate"] == "none")]
print(show[["id", "agg", "tau", "fired_full", "mrr_full", "changed", "wins", "losses"]].to_string(index=False))
print("\ngates max t0.6:")
g = T[(T["src"] == "train+pseudo") & (T["label"] == "allow") & (T["tau"] == 0.6) & (T["agg"] == "max")]
print(g[["id", "gate", "thr", "fired_full", "mrr_full", "changed"]].to_string(index=False))
print("\nn arms train+pseudo", int((T["src"] == "train+pseudo").sum()),
      "train+oracle", int((T["src"] == "train+oracle").sum()))
print("all pseudo/oracle arms changed?",
      T[T["src"].isin(["train+pseudo", "train+oracle"])]["changed"].unique())
