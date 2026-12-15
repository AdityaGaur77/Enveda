import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
ARM = "rank_m5_amean"


def m(r):
    r = np.asarray(r, float)
    return np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)


def load(name):
    df = pd.DataFrame(json.loads((W / name).read_text())["rows"]).set_index("key")
    df["delta"] = m(df[ARM]) - m(df.rank_model)
    df["cos1"] = np.where(df.truth_top1_modcos > 0, df.truth_top1_modcos ** 0.25, 0.0)
    return df


for name in ("analog_deployed_w4.json", "an_cold_enveda.json"):
    df = load(name)
    print("=" * 78)
    print(name, "net", df.delta.mean().round(4), "gains", int((df.delta > 0).sum()),
          "harm", int((df.delta < 0).sum()))
    g = df[df.delta > 0]
    print("gaining molecules:")
    print(g[["rank_model", ARM, "delta", "cos1", "n_analog", "truth_tmax", "truth_amax"]]
          .sort_values("delta", ascending=False).head(12).round(3).to_string())
    print("corr cos1/delta", df[["cos1", "delta"]].corr().iloc[0, 1].round(3),
          "rank corr", df[["cos1", "delta"]].corr(method="spearman").iloc[0, 1].round(3))
    print("cos1 bins:")
    df["bin"] = pd.cut(df.cos1, [-.01, 0, .6, .7, .75, .8, .85, 1.01])
    print(df.groupby("bin", observed=True).agg(n=("delta", "size"), total=("delta", "sum"),
                                               mean=("delta", "mean"), harm=("delta", lambda s: int((s < 0).sum())))
          .round(3).to_string())
    # how much of total gain comes from top decile of cos1?
    print("total delta", df.delta.sum().round(3),
          "from cos1>=0.7:", df.loc[df.cos1 >= 0.7, "delta"].sum().round(3),
          "n", int((df.cos1 >= 0.7).sum()))
