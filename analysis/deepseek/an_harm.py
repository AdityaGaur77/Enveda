import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
ARM = "rank_m5_amean"


def m(r):
    r = np.asarray(r, float)
    return np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)


for name in ("analog_deployed_w4.json", "an_cold_enveda.json"):
    df = pd.DataFrame(json.loads((W / name).read_text())["rows"]).set_index("key")
    df["delta"] = m(df[ARM]) - m(df.rank_model)
    df["cos1"] = np.where(df.truth_top1_modcos > 0, df.truth_top1_modcos ** 0.25, 0.0)
    print("=" * 70)
    print(name)
    print(df.loc[df.delta < 0, ["rank_model", ARM, "delta", "cos1", "n_analog", "truth_tmax", "truth_amax"]]
          .round(3).to_string())
    # what would a cos gate keep/remove of the *positive* mass?
    for tau in (0.6, 0.65, 0.7, 0.75):
        g = (df.cos1 >= tau) & (df.n_analog > 0)
        print(f"  tau {tau:.2f}: kept {int(g.sum()):2d} delta {df.delta[g].sum():+.3f} "
              f"harm {int((df.delta[g] < 0).sum())} removed_pos {df.delta[(~g) & (df.delta > 0)].sum():+.3f}")
