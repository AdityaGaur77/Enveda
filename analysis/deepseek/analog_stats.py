"""Aggregate analog_bench.json: baseline identity, 5-slot merge gain, paired bootstrap, buckets.

gain = 0.4 * (796/897) * mrr5, the same frozen arithmetic as absent.md/big_depth_gain.py.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
Q = 796 / 897
LAMS = (0.1, 0.2, 0.3, 0.5, 0.75)
BLAMS = (0.05, 0.1, 0.2)


def mrg_rows(r):
    r = np.asarray(r, float)
    return np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)


def mrg(r):
    return float(mrg_rows(r).mean())


def boot(a, b, n=4000, seed=7):
    rng = np.random.default_rng(seed)
    da, db = mrg_rows(a), mrg_rows(b)
    idx = rng.integers(0, len(da), (n, len(da)))
    d = (da[idx] - db[idx]).mean(1)
    return dict(mean=float(da.mean() - db.mean()),
                lo95=float(np.quantile(d, 0.025)), hi95=float(np.quantile(d, 0.975)),
                p=float((d <= 0).mean()))


def main():
    d = json.loads((W / "analog_bench.json").read_text())
    df = pd.DataFrame(d["rows"]).set_index("key")
    base = json.loads((W / "big_depth_bench.json").read_text())
    bdf = pd.DataFrame(base["rows"]).set_index("key")
    print("baseline identity vs big_depth_bench.json")
    for c in ("rank_pop", "rank_model", "rank_blend"):
        a = df[c].astype(float)
        b = bdf.reindex(df.index)[c].astype(float)
        print(f"  {c:12s} equal {int((a == b).sum())}/{len(df)}  maxabs {float((a - b).abs().max())}")
    print()

    arms = [c for c in df.columns if c.startswith("rank_") and df[c].notna().all()]
    rows = []
    for c in arms:
        r = df[c].astype(float)
        rows.append(dict(arm=c.replace("rank_", ""), top1=float((r <= 1).mean()),
                         top5=float((r <= 5).mean()), top25=float((r <= 25).mean()),
                         top60=float((r <= 60).mean()), median=float(r.median()),
                         mrr5=mrg(r), gain=0.4 * Q * mrg(r)))
    t = pd.DataFrame(rows).set_index("arm")
    t = t.sort_values("gain", ascending=False)
    base_g = t.loc["model", "gain"]
    t["marginal"] = t.gain - base_g
    print("all arms by 5-slot gain (gain = 0.4*q*mrr5; marginal vs rank_model)")
    print(t.head(20).round(5).to_string())
    print("\nbase: model gain %.5f, blend gain %.5f; bar +0.015 tie band +0.008"
          % (t.loc["model", "gain"], t.loc["blend", "gain"]))

    print("\nfusion ladder (lambda on z(analog), arm rank_m{1..5}_amax_k5)")
    for i, lam in enumerate(LAMS, 1):
        c = f"rank_m{i}_amax_k5"
        r = df[c].astype(float)
        print(f"  lambda {lam:4.2f}  top5 {(r <= 5).mean():.2f}  median {r.median():7.0f}"
              f"  gain {0.4 * Q * mrg(r):+.5f}  marginal {0.4 * Q * mrg(r) - base_g:+.5f}")
    print("\nfusion ladder on blend (arm rank_b{1..3}_amax)")
    for i, lam in enumerate(BLAMS, 1):
        c = f"rank_b{i}_amax"
        r = df[c].astype(float)
        print(f"  lambda {lam:4.2f}  top5 {(r <= 5).mean():.2f}  median {r.median():7.0f}"
              f"  gain {0.4 * Q * mrg(r):+.5f}  marginal {0.4 * Q * mrg(r) - t.loc['blend', 'gain']:+.5f}")

    print("\nrobustness: how many neighbours are used")
    for c in ["amax_k1", "amax_k5", "amax_k10", "amax_k30", "amax", "amean", "tmax"]:
        r = df[f"rank_{c}"].astype(float)
        print(f"  {c:10s} top1 {(r <= 1).mean():.2f} top5 {(r <= 5).mean():.2f}"
              f" median {r.median():7.0f} mrr5 {mrg(r):.4f} gain {0.4 * Q * mrg(r):+.5f}")

    print("\npaired bootstrap, 5-slot mrr delta (4000 draws)")
    for arm, ref in [("rank_amax_k5", "rank_model"), ("rank_m5_amax_k5", "rank_model"),
                     ("rank_m4_amax_k5", "rank_model"), ("rank_m3_amax_k5", "rank_model"),
                     ("rank_m1_amax_k5", "rank_model"), ("rank_amax_k5", "rank_blend"),
                     ("rank_b3_amax", "rank_blend")]:
        b = boot(df[arm].astype(float), df[ref].astype(float))
        print(f"  {arm:16s} vs {ref:11s} delta {b['mean']:+.5f} 95% [{b['lo95']:+.5f},{b['hi95']:+.5f}]"
              f" p<=0 {b['p']:.3f}")

    print("\nrescue / break (<=5 slots)")
    r0 = df.rank_model.astype(float)
    for c in ["rank_amax_k5", "rank_m5_amax_k5", "rank_m3_amax_k5"]:
        r = df[c].astype(float)
        print(f"  {c:16s} rescue {int(((r0 > 5) & (r <= 5)).sum()):3d}  break {int(((r0 <= 5) & (r > 5)).sum()):3d}"
              f"  top60 {int((r <= 60).sum()):3d}  median {r.median():.0f}")

    print("\nbucket by best distinct-analogue Tanimoto (truth_tmax)")
    bins = [0, 0.3, 0.45, 0.6, 2.0]
    lab = ["<0.30", "0.30-0.45", "0.45-0.60", ">=0.60"]
    bdf2 = df.copy()
    bdf2["tbin"] = pd.cut(bdf2.truth_tmax.astype(float), bins, labels=lab, right=False)
    for b in lab:
        g = bdf2[bdf2.tbin == b]
        if not len(g):
            continue
        r = g.rank_amax_k5.astype(float)
        m = g.rank_model.astype(float)
        print(f"  {b:9s} n {len(g):2d}  model top5 {(m <= 5).mean():.2f} mrr5 {mrg(m):.4f}"
              f" | analog top5 {(r <= 5).mean():.2f} mrr5 {mrg(r):.4f}"
              f" | gain {0.4 * Q * (mrg(r) - mrg(m)):+.5f}")
    print("\n  truth_tmax quantiles:", df.truth_tmax.astype(float).quantile([.1, .25, .5, .75, .9]).round(3).to_dict())
    print("  keys with a >=0.60 analogue:", int((df.truth_tmax >= 0.6).sum()),
          "| >=0.45:", int((df.truth_tmax >= 0.45).sum()),
          "| >=0.30:", int((df.truth_tmax >= 0.30).sum()), "/ 100")
    print("  neighbors per key:", df.n_analog.describe()[["min", "50%", "max"]].round(1).to_dict())
    print("  top-1 neighbour modcos:", df.truth_top1_modcos.astype(float).quantile([.1, .5, .9]).round(3).to_dict())


if __name__ == "__main__":
    main()
