"""T13_BLIND: build a compact per-list cache for the r5-clean 116 under each order mode."""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import n1_leakfree as n  # noqa: E402


def z(v):
    v = np.asarray(v, float)
    m, s = np.nanmean(v), np.nanstd(v)
    return np.nan_to_num((v - m) / s) if s > 0 else np.zeros(len(v))


def main():
    modes = sys.argv[1:] or ["nnpop", "san", "nnonly"]
    c41 = n.load_c41()
    clean_df = pd.read_parquet(W / "r5_clean150.parquet")
    clean = set(clean_df.key.astype(str))
    pop_df = pd.read_parquet(W / "r5_pool_cands2_all.parquet", columns=["qk", "skey", "pop"])
    pop_df = pop_df[pop_df.qk.astype(str).isin(clean)]
    POP = {(str(a), str(b)): float(c) for a, b, c in zip(pop_df.qk, pop_df.skey, pop_df["pop"])}
    for mode in modes:
        Q, _ = n.load_lists(c41, mode)
        for d in Q:
            pv = np.array([POP.get((d["qk"], k), np.nan) for k in d["keys"]], float)
            if not np.isfinite(pv).any():
                pv = np.zeros(len(pv))
            else:
                pv = np.where(np.isfinite(pv), pv, np.nanmin(pv))
            d["zpop"] = z(pv)
        out = [{k: d[k] for k in ("qk", "h", "S", "keys", "raw", "t", "weak", "has_mh",
                                  "formula", "metric", "zpop", "n_pool")} for d in Q]
        p = W / f"t13b_Q_{mode}.pkl"
        pickle.dump(out, open(p, "wb"))
        print("wrote", p, len(out), flush=True)


if __name__ == "__main__":
    main()
