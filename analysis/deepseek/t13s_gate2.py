"""T13_SUBF step 8b (corrected): the gate on the shipped r2w swap, leader = pre-swap rank 1."""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import t13s_price as P  # noqa: E402

B = pickle.load(open(W / "t13s_bench.pkl", "rb"))
COV, Q0 = B["cov"], P.Q0
rr = P.rr


def cov(d, s):
    i = d["S"].index(s)
    c = np.asarray(COV[d["qk"]]["cov"], float)
    return c[i] if i < len(c) else np.nan


print("list        pre_t  cov(leader) cov(challenger)  gate   delta_swap")
pass_, block, tot = 0, 0, 0.0
for d in Q0:
    if d["qk"] not in P.moved:
        continue
    lead, chal = d["S"][0], d["S"][1]
    c1, c2 = cov(d, lead), cov(d, chal)
    ok = bool(np.isfinite(c1) and np.isfinite(c2) and c2 >= c1)
    dl = rr({1: 2, 2: 1}.get(d["t"], d["t"])) - rr(d["t"])
    pass_ += ok
    block += (not ok)
    tot += dl
    print("%-11s %2d    %.3f        %.3f         %-5s  %+0.3f" % (d["qk"], d["t"], c1, c2, ok, dl))
print("\ngate passes %d / blocks %d of %d fires; swap total %+0.3f units; gated total %+0.3f" %
      (pass_, block, pass_ + block, tot, sum((rr({1: 2, 2: 1}.get(d["t"], d["t"])) - rr(d["t"]))
                                             for d in Q0 if d["qk"] in P.moved
                                             and np.isfinite(cov(d, d["S"][0])) and np.isfinite(cov(d, d["S"][1]))
                                             and cov(d, d["S"][1]) >= cov(d, d["S"][0]))))

# coverage of truth vs incumbent, rank-1 lists (pre state)
t1 = [d for d in Q0 if d["t"] == 1]
inc = np.array([cov(d, d["S"][0]) for d in t1])
oth = np.array([np.nanmax([cov(d, d["S"][j]) for j in range(1, min(5, len(d["S"])))]) for d in t1])
print("\nrank-1 lists n=%d: mean cov leader %.3f | mean best of ranks 3-5 %.3f | median %.3f / %.3f" %
      (len(t1), np.nanmean(inc), np.nanmean(oth), np.nanmedian(inc), np.nanmedian(oth)))

pres = [d for d in Q0 if 1 <= d["t"] <= 10]
ct = np.array([cov(d, d["S"][d["t"] - 1]) for d in pres])
print("truth in top 10 n=%d: mean cov(truth) %.3f, median %.3f" % (len(pres), np.nanmean(ct), np.nanmedian(ct)))
