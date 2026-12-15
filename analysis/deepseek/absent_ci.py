"""Bootstrap CIs for each rescue, in board (MRR) units."""
import pathlib

import numpy as np
import pandas as pd

R = pathlib.Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"
RNG = np.random.default_rng(23)


def boot(x, n=20000):
    x = np.asarray(x, float)
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    bs = x[idx].mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


b = pd.read_parquet(R / "work/hardbench/baseline_ranks.parquet")
cut = b[~b.truth_in_cap]
H25 = float(np.mean(1.0 / np.arange(1, 26)))     # mean 1/rank if it lands anywhere in 1..25

print("===== R1 cap per window size =====")
print("same ordering (engine): every cap >= 60 adds 0 truths to the top 25 -> +0.0000 [-0.0000,+0.0000]")
fr = cut.frag_def.astype(float).values
for cap in (60, 100, 200, 500):
    r = 1 + (fr - 1) * cap / 60.0            # exchangeable extra candidates
    rec = np.where(r <= 25, 1.0 / np.maximum(r, 1), 0.0) * (len(cut) / len(b))
    m, lo, hi = boot(rec)
    print(f"  cap {cap:>3} + rerank(frag_def), exchangeable projection: {m:+.4f} [{lo:+.4f},{hi:+.4f}]")
# measured-but-truncated upper bound: rank inside the 61-row list only
rec = np.where(fr <= 25, 1.0 / np.maximum(fr, 1), 0.0) * (len(cut) / len(b))
m, lo, hi = boot(rec)
print(f"  upper bound, 61-row list only (rivals 61-466 not scored): {m:+.4f} [{lo:+.4f},{hi:+.4f}]")

print("\n===== R2 formula / adduct re-voting =====")
print("  measured 0.000 gain, 4/1960 fires -> +0.0000 [+0.0000,+0.0000]")

print("\n===== R3 two-pass / deep tier =====")
bd = pd.read_parquet(W / "big_depth_windows.parquet")
print(f"  (big_depth already reports +0.0048 for the 5-slot merge and +0.0115 headline;"
      f" reproducing the CI below)")

# tier: 100 rows of rank_model / rank_blend in the bench json
import json

D = pd.DataFrame(json.loads((W / "big_depth_bench.json").read_text(encoding="utf-8"))["rows"])
for col, lab in (("rank_model", "spectrum-only"), ("rank_blend", "blend")):
    r = D[col].values.astype(float)
    mrr25 = np.where(r <= 25, 1 / r, 0.0)
    m, lo, hi = boot(mrr25)
    print(f"  {lab:13s} MRR@25 {m:.4f} [{lo:.4f},{hi:.4f}]"
          f"  x 0.388 all-25-slots: {0.388*m:.4f} [{0.388*lo:.4f},{0.388*hi:.4f}]")
    # 5-slot merge: rank 1..5 -> output 2,4,6,8,10 ; nothing above 5
    slots = np.array([2, 4, 6, 8, 10], float)
    gain = np.zeros_like(r)
    for k in range(1, 6):
        gain[r == k] = 1.0 / slots[k - 1]
    g = gain * 0.4 * 0.887          # big_depth's hidden-share/coverage factor
    m5, lo5, hi5 = boot(g)
    print(f"  {lab:13s} 5-slot merge    {m5:+.4f} [{lo5:+.4f},{hi5:+.4f}]")

print("\n===== scaling: what the cap channel can possibly explain =====")
print(f"  hardbench cut rate {len(cut)/len(b):.4f} vs hidden absent bucket 0.388")
print(f"  a perfect fix of the *whole* cap channel would top out at {0.388*(len(cut)/len(b)):.4f}"
      f" even if every cut truth became rank 1")
print("  => ~{:.1f} % of the absent bucket is even addressable by a cap".format(
    100 * (len(cut) / len(b)) / 0.388))
