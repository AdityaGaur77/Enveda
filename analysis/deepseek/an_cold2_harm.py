import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek/work")
ARM = "rank_m5_amean"


def m(r):
    r = np.asarray(r, float)
    return np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)


df = pd.DataFrame(json.loads((W / "an_cold2.json").read_text())["rows"]).set_index("key")
df["delta"] = m(df[ARM]) - m(df.rank_model)
df["cos1"] = np.where(df.truth_top1_modcos > 0, df.truth_top1_modcos ** 0.25, 0.0)
print(df.loc[df.delta < 0, ["rank_model", ARM, "delta", "cos1", "n_analog", "truth_tmax"]].round(3).to_string())
print("gains", int((df.delta > 0).sum()), "total", df.delta.sum().round(3))
