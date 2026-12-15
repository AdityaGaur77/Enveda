"""T13_SUBF step 2: signal power of MS2 subformula coverage on ranks 1-5, before any rule."""
import json
import pickle
from collections import Counter

import numpy as np

W = r"analysis/deepseek/work"
B = pickle.load(open(f"{W}/t13s_bench.pkl", "rb"))
Q, COV = B["Q"], B["cov"]


def cv(d):
    return np.asarray(COV[d["qk"]]["cov"], float)


rows = []
for d in Q:
    c = cv(d)
    rows.append(dict(qk=d["qk"], t=d["t"], h=d["h"], n=len(c),
                     c1=c[0] if np.isfinite(c[0]) else np.nan,
                     c25=np.nanmax(c[1:5]) if np.isfinite(c[1:5]).any() else np.nan,
                     c15=np.nanmax(c[1:5]) - c[0] if np.isfinite(c[0]) else np.nan))

print("lists", len(Q), "truth ranks", dict(sorted(Counter(d["t"] for d in Q).items())))

# 1) truth at ranks 2-5: is it the coverage argmax of ranks 2-5? and argmax of 1-5?
b25 = [r for r in rows if 2 <= r["t"] <= 5]
hit = sum(1 for r in b25 if np.isfinite(cv(next(d for d in Q if d["qk"] == r["qk"]))[r["t"] - 1])
          and np.isfinite(r["c25"]) and abs(cv(next(d for d in Q if d["qk"] == r["qk"]))[r["t"] - 1] - r["c25"]) < 1e-9)
print(f"\ntruth at ranks 2-5: {len(b25)} lists; truth is the top coverage among ranks 2-5 on {hit}")
for r in b25:
    d = next(x for x in Q if x["qk"] == r["qk"])
    c = cv(d)
    ct = c[r["t"] - 1]
    idx = np.argsort(-np.where(np.isfinite(c[:5]), c[:5], -9))[:5]
    print("  t=%d cov(1..5)=%s  truth cov=%.3f  truth cov-rank among 1-5=%d" %
          (r["t"], np.round(c[:5], 3), ct, 1 + list(idx).index(r["t"] - 1)))

# 2) rank-1 lists: does any 2-5 candidate beat the leader's coverage, and by how much?
b1 = [r for r in rows if r["t"] == 1]
gaps = np.array([r["c15"] for r in b1 if np.isfinite(r["c15"])])
print(f"\nrank-1 lists: {len(b1)}; a ranks 2-5 candidate out-covers the leader on "
      f"{int((gaps > 0).sum())}/{len(gaps)} (gap>0.01: {int((gaps > 0.01).sum())}, >0.05: {int((gaps > 0.05).sum())})")
print("  gap q", np.round(np.quantile(gaps, [.1, .25, .5, .75, .9]), 3))

# 3) ranks 2-5 lists: truth's coverage gap over the incumbent rank 2
g2 = []
for r in b25:
    d = next(x for x in Q if x["qk"] == r["qk"])
    c = cv(d)
    g2.append(c[r["t"] - 1] - c[1])
print(f"\ntruth(2-5) minus incumbent rank2 cov: +on {sum(g > 0 for g in g2)}/{len(g2)}; "
      f"median {np.median(g2):+.3f}; values {np.round(np.sort(g2), 3)}")

# 4) coverage vs truth rank overall (ranks 1-10 where truth present)
pres = [r for r in rows if 1 <= r["t"] <= 10]
rr = np.array([r["t"] for r in pres], float)
cc = np.array([cv(next(d for d in Q if d["qk"] == r["qk"]))[r["t"] - 1] for r in pres])
print(f"\ntruth-in-10 lists {len(pres)}; Spearman(cov_truth, truth_rank) = "
      f"{np.corrcoef(np.argsort(np.argsort(cc)), np.argsort(np.argsort(rr)))[0,1]:+.3f}")
print("mean cov of truth by rank:",
      {k: round(float(np.mean([c for c, t in zip(cc, rr) if t == k])), 3) for k in range(1, 6) if (rr == k).any()})
json.dump(dict(n=len(Q), b25=len(b25), argmax25=hit, b1=len(b1), beat=int((gaps > 0).sum()),
               gaps=[float(x) for x in gaps], g2=[float(x) for x in g2]),
          open(f"{W}/t13s_power.json", "w"), indent=1)
