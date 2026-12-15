"""Summary table for the deployed re-bench (pow 1 = bench weighting, pow 4 = notebook weighting)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek")))
import analog_bench as ab

W = ab.WORK


def table(path):
    d = json.loads((W / path).read_text())
    df = pd.DataFrame(d["rows"])
    out = {}
    for arm in ("rank_amax", "rank_amax_k1", "rank_amax_k5", "rank_amax_k10",
                "rank_m5_amax", "rank_m5_amax_k5", "rank_m5_amax_sharp"):
        if arm not in df:
            continue
        r = df[arm].astype(float)
        out[arm] = dict(top1=float((r <= 1).mean()), top5=float((r <= 5).mean()),
                        top25=float((r <= 25).mean()), median=float(r.median()),
                        mrr5=float(np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0).mean()))
        out[arm]["gain"] = 0.4 * ab.Q * out[arm]["mrr5"]
        if arm.startswith("rank_m"):
            out[arm]["gain_marginal_over_model"] = out[arm]["gain"] - 0.4 * ab.Q * 0.0135
    # rescue/break against the base tier top-5
    base = df.rank_model.astype(float)
    for arm in ("rank_amax_k5", "rank_m5_amax_k5"):
        r = df[arm].astype(float)
        out.setdefault("rescue_" + arm, dict(
            rescued=int(((base > 5) & (r <= 5)).sum()), broken=int(((base <= 5) & (r > 5)).sum())),
            )
    out["coverage"] = dict(with_analog=int((df.n_analog > 0).sum()),
                           median_n=int(df.n_analog.median()),
                           truth_top1_modcos_median=float(df.truth_top1_modcos.median()))
    return out


for name, path in (("pow1", "analog_deployed_w1.json"), ("pow4", "analog_deployed_w4.json")):
    if not (W / path).exists():
        print(name, "missing", path)
        continue
    print("=" * 20, name)
    t = table(path)
    for k, v in t.items():
        print(f"  {k:54s} {v}")
