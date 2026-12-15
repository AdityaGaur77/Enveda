import json
from pathlib import Path
import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
df = pd.DataFrame(json.loads((W / "an_slots_score_warm.json").read_text())["rows"])
d = df[df.status == "ok"]


def mrr(r):
    r = np.asarray(r, float)
    return np.where((r >= 1) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


def boot(a, b, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    i = rng.integers(0, len(a), (n, len(a)))
    dd = (a[i] - b[i]).mean(1)
    return float(a.mean() - b.mean()), float(np.quantile(dd, .025)), float(np.quantile(dd, .975))


base = mrr(pd.to_numeric(d.r_shipped5))
for name in ("r_slots1", "r_slots2", "r_slots3", "r_slots7", "r_rank1_13579", "r_rank1_12468", "r_rank1_12345"):
    v = mrr(pd.to_numeric(d[name]))
    print(name, round(v.mean(), 5), ["%+.5f" % x for x in boot(v, base)])
print("base", round(base.mean(), 5))
