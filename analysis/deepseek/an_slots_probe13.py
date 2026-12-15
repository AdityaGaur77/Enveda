import json
from pathlib import Path
import pandas as pd
import numpy as np

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
df = pd.DataFrame(json.loads((W / "an_slots_score_warm.json").read_text())["rows"])
ok = df[df.status == "ok"]
g = pd.to_numeric(ok.gap) / pd.to_numeric(ok.top1_score).clip(lower=1e-9)
print("gap_frac quantiles", g.quantile([0, .1, .25, .5, .75, .9, 1]).round(3).to_dict())
print("n gap_frac>=.25", int((g >= .25).sum()), ">=.5", int((g >= .5).sum()))
c = pd.to_numeric(ok.top1_cos)
print("cos quantiles", c.quantile([0, .1, .25, .5, .75, .9, 1]).round(3).to_dict())
na = pd.to_numeric(ok.n_agree)
print("n_agree dist", na.value_counts().sort_index().to_dict())
print("n_cand quantiles", pd.to_numeric(ok.n_cand).quantile([0, .5, 1]).to_dict())
print("n_new dist", pd.to_numeric(ok.n_new).value_counts().sort_index().to_dict())
print("n_rows quantiles", pd.to_numeric(ok.n_rows).quantile([0, .5, 1]).to_dict())
# tier found rate
print("tier found (truth_rank>0):", int((pd.to_numeric(ok.truth_rank) > 0).sum()), "/", len(ok))
