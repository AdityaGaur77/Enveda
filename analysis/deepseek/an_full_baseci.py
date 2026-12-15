"""Paired bootstrap for the base list vs the shipped arm (the one pair an_full_bench does not store)."""
import json
from pathlib import Path

import numpy as np

W = Path("analysis/deepseek/work")
for name in ("an_full_warm.json", "an_full_cold.json", "an_full_warm_fit.json"):
    d = json.loads((W / name).read_text())
    rows = d["rows"]
    base = np.array([np.nan if r["shipped_cos4"] is None else float(r["shipped_cos4"]) for r in rows])
    mod = np.array([np.nan if r["rank_model"] is None else float(r["rank_model"]) for r in rows])
    rng = np.random.default_rng(11)
    n = len(rows)
    idx = rng.integers(0, n, (4000, n))

    def m25(r):
        r = np.where(np.isnan(r), np.inf, r)
        return np.where(r <= 25, 1 / np.maximum(r, 1), 0.0)

    def m5(r):
        r = np.where(np.isnan(r), np.inf, r)
        return np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)

    for name2, fn in (("MRR25", m25), ("mrr5", m5)):
        a, b = fn(mod), fn(base)
        dd = (a[idx] - b[idx]).mean(1)
        print("%-22s base-vs-shipped %-6s %+0.5f [%+0.5f,%+0.5f]"
              % (name, name2, a.mean() - b.mean(), np.quantile(dd, 0.025), np.quantile(dd, 0.975)))
