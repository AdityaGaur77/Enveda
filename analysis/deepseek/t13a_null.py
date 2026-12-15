"""T13_ARMC null price: what an uninformative rank-1 revert costs on r5 production-like lists.

The arm-c move is: promote the pre-merge leader (at final-list rank k) to rank 1 and demote the
current leader to rank 2. With no rank-1 information in the arm-c condition, its expected value
on a list is the blind-move value, which is a function of the truth-rank histogram of the list.
Measured here on the 116 r5 clean lists under the nnpop order (the order on which truth sits at
rank 1 for 27% of lists, i.e. production-like) and reported as units and as board flips.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import n1_leakfree as n1

W = n1.W
RR = lambda t: (1.0 / t) if 1 <= t <= 25 else 0.0


def hists(c41):
    out = {}
    for mode in ("nnpop", "san"):
        clean_df = pd.read_parquet(W / "r5_clean150.parquet")
        clean = set(clean_df.key.astype(str))
        truth = dict(zip(clean_df.key.astype(str), clean_df.truth_skey.astype(str)))
        rows = {str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_300.pkl")["rows"] if str(r["qk"]) in clean}
        rows.update({str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_1000.pkl")["rows"] if str(r["qk"]) in clean})
        pop_df = pd.read_parquet(W / "r5_pool_cands2_all.parquet", columns=["qk", "skey", "pop"])
        pop_df = pop_df[pop_df.qk.astype(str).isin(clean)]
        pop = {(str(a), str(b)): float(c) for a, b, c in zip(pop_df.qk, pop_df.skey, pop_df["pop"])}
        ts = []
        for qk, r in rows.items():
            if len(r["keys"]) < 2:
                continue
            nn = sum(n1.LAM[m] * n1.z(r[m]) for m in n1.MODELS)
            pv = np.array([pop.get((qk, str(k)), np.nan) for k in r["keys"]], float)
            pv = np.where(np.isfinite(pv), pv, np.nanmin(pv) if np.isfinite(pv).any() else 0.0)
            base = nn + 0.25 * n1.z(pv) if mode == "nnpop" else n1.z(r["san"])
            order = np.argsort(-base, kind="stable")[:25]
            keys = [str(r["keys"][i]) for i in order]
            ts.append(keys.index(truth[qk]) + 1 if truth[qk] in keys else 0)
        out[mode] = ts
    return out


def blind(k, hist, n):
    """Mean per-list dMRR of 'promote rank k to 1' over a list whose truth rank is drawn from hist."""
    tot = 0.0
    for t, c in hist.items():
        if t == 0:
            continue
        if t == 1:
            tot += c * (RR(2) - RR(1))              # leader demoted to 2
        elif t <= k:
            tot += c * (RR(t - 1) - RR(t))          # shifted up one slot by the removal
        elif t == k:
            tot += c * (RR(1) - RR(t))
    # t == k handled above by the t<=k branch only when t<k; fix by exact enumeration instead
    tot = 0.0
    for t, c in hist.items():
        if t == 0:
            continue
        if t == 1:
            d = RR(2) - RR(1)
        elif t == k:
            d = RR(1) - RR(k)
        elif 2 <= t < k:
            d = RR(t - 1) - RR(t)
        else:
            d = 0.0
        tot += c * d
    return tot / n


def main():
    c41 = n1.load_c41()
    H = hists(c41)
    out = {}
    for mode, ts in H.items():
        hist = Counter(ts)
        n = len(ts)
        curve = {str(k): round(blind(k, hist, n), 5) for k in range(2, 8)}
        # conditional on the move being a pure 1<->2 revert
        out[mode] = dict(lists=n, truth_rank_hist={str(k): v for k, v in sorted(hist.items())},
                         p1=round(hist.get(1, 0) / n, 4), p2=round(hist.get(2, 0) / n, 4),
                         blind_dmrr_per_list=curve,
                         blind_dmrr_units_all=round(sum(blind(k, hist, n) for k in range(2, 8)), 4))
        print(mode, json.dumps(out[mode], indent=1))
    (W / "t13a_null.json").write_text(json.dumps(out, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
