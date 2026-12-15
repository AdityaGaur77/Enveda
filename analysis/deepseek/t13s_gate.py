"""T13_SUBF step 8: the deployment-relevant arm - gate the shipped r2w rank-1 swap with coverage.

For every list the shipped rule (p531wcap cell 41, arm a + b-nonweak/b-weak caps 15/30) would fire on
this bench, print leader/challenger coverage and the MRR delta of the swap it makes.
"""
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import t13s_price as P  # noqa: E402

B = pickle.load(open(W / "t13s_bench.pkl", "rb"))
COV, Q2 = B["cov"], P.Q2


def cov(d, s):
    i = d["S"].index(s)
    return np.asarray(COV[d["qk"]]["cov"], float)[i] if i < len(COV[d["qk"]]["cov"]) else np.nan


print("idx qk        truth(pre)  cov(lead) cov(chal)  gate  delta(swap)")
tot = {"pass": 0, "block": 0}
for d in Q2:
    if not d["qk"] in P.moved:
        continue
    lead, chal = d["S"][0], d["S"][1]          # already swapped: rank1 = challenger
    c_lead, c_chal = cov(d, lead), cov(d, chal)
    ok = bool(np.isfinite(c_chal) and np.isfinite(c_lead) and c_chal >= c_lead)
    tot["pass" if ok else "block"] += 1
    print("%-10s pre_t=%2d  %.3f     %.3f     %-5s  %+0.4f" %
          (d["qk"], d["t0"], c_lead, c_chal, ok, P.delta_of(d, list(d["S"]))))

print("\ngate passes", tot["pass"], "blocks", tot["block"], "of", tot["pass"] + tot["block"], "fires")
