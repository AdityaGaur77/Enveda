import json
from pathlib import Path
import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
Q = 796 / 897
res = pd.read_csv(W / "aa_rescore.csv").set_index("key")
base = pd.DataFrame(json.loads((W / "analog_bench.json").read_text())["rows"]).set_index("key")
sm = pd.read_parquet(W / "aa_selfmatch.parquet").set_index("key")

arm = res["rank_same_e4_sum"].astype(float).reindex(base.index).values
b = base.rank_model.astype(float).values
known = (sm.self_modcos.reindex(base.index).values >= 0.6)


def m(r):
    return np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)


rng = np.random.default_rng(0)
n = len(arm)
idx = rng.integers(0, n, (4000, n))
da, db = m(arm), m(b)
d = (da[idx] - db[idx]).mean(1)
print("deployed arm (same adduct, cos^4, sum) vs base rank_model")
print("delta mrr5 mean %+0.5f  95%% [%+0.5f, %+0.5f]  p<=0 %.3f"
      % (da.mean() - db.mean(), np.quantile(d, .025), np.quantile(d, .975), (d <= 0).mean()))
print("gain  = 0.4*Q*mrr5: %.5f  (0.4*Q*delta = %+.5f)"
      % (0.4 * Q * da.mean(), 0.4 * Q * (da.mean() - db.mean())))
print("truth top1/top5: %.2f / %.2f  median %.0f"
      % ((arm <= 1).mean(), (arm <= 5).mean(), np.median(arm)))
for label, mask in [("library-known (96)", known), ("NOT library-known (4)", ~known)]:
    a = da[mask].mean() if mask.sum() else 0.0
    bb = db[mask].mean() if mask.sum() else 0.0
    print(f"  {label:24s} n {mask.sum():3d} delta mrr5 {a - bb:+.5f}  gain {0.4 * Q * (a - bb):+.5f}")
