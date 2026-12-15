"""Where does the analog gain come from? Conditional on how close the best analogue is.

If the channel only fires when a near-duplicate analogue exists in the reference library, it is a
near-duplicate detector and says little about withheld queries. If it fires with loose analogues
(best Tanimoto 0.3-0.5), it is doing real analog voting.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
Q = 796 / 897
df = pd.DataFrame(json.loads((W / "analog_bench.json").read_text())["rows"])
df = df.set_index("key")


def mrg(r):
    r = np.asarray(r, float)
    return float(np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0).mean())


bins = [0, 0.3, 0.45, 0.6, 1.01]
lab = ["<0.3", "0.3-0.45", "0.45-0.6", ">0.6"]
df["tbin"] = pd.cut(df.truth_tmax, bins, labels=lab, right=False)

arms = ["rank_model", "rank_blend", "rank_amax", "rank_amax_k5", "rank_m5_amax_k5", "rank_tmax"]
print("n per bucket:", df.tbin.value_counts().reindex(lab).to_dict())
print("\nper bucket (top5 / top25 / top60 / median rank)")
for arm in arms:
    print(f"\n{arm}")
    for b in lab:
        g = df[df.tbin == b]
        if not len(g):
            continue
        r = g[arm].astype(float)
        print(f"  {b:9s} n {len(g):2d}  top5 {(r <= 5).mean():.2f}  top25 {(r <= 25).mean():.2f}"
              f"  top60 {(r <= 60).mean():.2f}  med {r.median():7.0f}  merge_mrr {mrg(r):.4f}")

print("\ngain decomposition (5-slot), whole set")
for arm in arms:
    print(f"  {arm:16s} mrr {mrg(df[arm]):.5f}  gain {0.4 * Q * mrg(df[arm]):+.5f}")

print("\n5-slot mass by bucket (sum of 1/(2r), r<=5, divided by n_total)")
for arm in ["rank_model", "rank_amax", "rank_m5_amax_k5"]:
    r = df[arm].astype(float)
    m = np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)
    print(f"  {arm:16s}", {b: round(float(m[(df.tbin == b).values].sum() / len(df)), 5) for b in lab})

print("\nrescues: model rank >5 -> analog rank <=5, by bucket")
r0, r1 = df.rank_model.astype(float), df.rank_m5_amax_k5.astype(float)
for b in lab:
    g = df.tbin == b
    print(f"  {b:9s} in {int(((r0 > 5) & (r1 <= 5) & g).sum()):2d}  out {int(((r0 <= 5) & (r1 > 5) & g).sum()):2d}"
          f"  of {int(g.sum()):2d}")

print("\nhow many molecules have any near-duplicate analogue?")
print("  truth_tmax >= 0.7:", int((df.truth_tmax >= 0.7).sum()), "/", len(df))
print("  truth_tmax >= 0.6:", int((df.truth_tmax >= 0.6).sum()), "/", len(df))
print("  truth_tmax >= 0.5:", int((df.truth_tmax >= 0.5).sum()), "/", len(df))

print("\ntop-1 neighbour Tanimoto to truth (structure), by whether analog worked")
hit = df.rank_amax <= 5
print("  hit  n", int(hit.sum()), "median top1 Tani", round(df.loc[hit, "truth_top1_modcos"].median(), 3))
print("  miss n", int((~hit).sum()), "median top1 Tani", round(df.loc[~hit, "truth_top1_modcos"].median(), 3))
print("  hit mean truth_tmax", round(df.loc[hit, "truth_tmax"].mean(), 3),
      " miss", round(df.loc[~hit, "truth_tmax"].mean(), 3))
