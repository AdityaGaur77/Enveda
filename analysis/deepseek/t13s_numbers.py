"""T13_SUBF step 9: the exact numbers the report cites, all on the post-wcap base."""
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import t13s_price as P  # noqa: E402

B = pickle.load(open(W / "t13s_bench.pkl", "rb"))
Q0, Q2 = P.Q0, P.Q2
rr = P.rr


def stats(Qx, tag):
    m = np.mean([rr(d["t"]) for d in Qx])
    sd = np.std([rr(d["t"]) for d in Qx], ddof=1)
    print("%s MRR %.4f  sd %.4f  SE %.4f  fit %.4f test %.4f  truth-in %d" %
          (tag, m, sd, sd / np.sqrt(len(Qx)),
           np.mean([rr(d["t"]) for d in Qx if d["h"] == 0]), np.mean([rr(d["t"]) for d in Qx if d["h"] == 1]),
           sum(1 for d in Qx if d["t"])))
    print("   ranks", dict(sorted(Counter(d["t"] for d in Qx).items())))


stats(Q0, "pre-wcap ")
stats(Q2, "post-wcap")

band2 = [d for d in Q2 if 2 <= d["t"] <= 5]
ceilB = sum(rr(2) - rr(d["t"]) for d in band2)
ceilA = sum(rr(1) - rr(d["t"]) for d in Q2 if d["t"] == 2)
print("\npost: truth at 2-5 =", len(band2), "ranks", dict(sorted(Counter(d["t"] for d in band2).items())))
print("ceiling 2-5 -> rank 2: %+0.3f units = %+0.5f MRR = %+0.004f board" % (ceilB, ceilB / 116, ceilB * 0.002))
print("ceiling rank2 -> rank 1: %+0.3f units = %+0.5f MRR = %+0.004f board" % (ceilA, ceilA / 116, ceilA * 0.002))
print("ceiling both: %+0.3f units = %+0.4f board" % (ceilB + ceilA, (ceilB + ceilA) * 0.002))

# error bars on a units delta: paired binomial over fired truth-bearing lists
print("\nunit -> per-list MRR step at rank1/2/3:", [round(rr(k), 3) for k in (1, 2, 3)])
print("one rank-2 rescue = +0.500 units; one rank-1 break = -0.500 units")
