"""AN-REVERSE diagnostics: firing rate, margin/gap sensitivity, paired bootstrap."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
WORK = HERE / "work"


def m(v, tag, margin):
    swaps = fix = brk = 0
    d = []
    for key, g in v.groupby("key"):
        g = g.sort_values("prank")
        if len(g) < 2:
            continue
        a, b = g.iloc[0], g.iloc[1]
        sw = np.isfinite(a[tag]) and np.isfinite(b[tag]) and (b[tag] - a[tag] > margin)
        if sw:
            swaps += 1
            if b.tt > a.tt + 1e-9:
                fix += 1
            elif b.tt < a.tt - 1e-9:
                brk += 1
        d.append((b.tt - a.tt) if sw else 0.0)
    return swaps, fix, brk, np.asarray(d)


def boot(d, n=4000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), (n, len(d)))
    means = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5)), float((means <= 0).mean())


for tag, name in (("warm", "an_reverse_warm.parquet"), ("cold", "an_reverse_cold.parquet")):
    p = WORK / name
    if not p.exists():
        print(f"== {tag}: missing"); continue
    df = pd.read_parquet(p)
    print(f"\n== {tag}: rows {len(df)} queries {df.key.nunique()}")
    print("  n_analog", df.n_analog.describe().round(1).to_dict())
    print("  rank1 TT", round(float(df[df.prank == 1].tt.mean()), 4),
          "rank2 TT", round(float(df[df.prank == 2].tt.mean()), 4))
    for tagv in ("rev_mean", "rev_t3", "rev_w"):
        for margin in (0.02, 0.05, 0.10, 0.15):
            s, f, b, d = m(df, tagv, margin)
            if margin == 0.05:
                mu, lo, hi, ple = boot(d)
                print(f"  {tagv:9s} m {margin:.2f}: swaps {s:3d} fix {f:3d} brk {b:3d} "
                      f"dTT {mu:+.4f} [{lo:+.4f},{hi:+.4f}] p(<=0) {ple:.3f}")
            else:
                print(f"  {tagv:9s} m {margin:.2f}: swaps {s:3d} fix {f:3d} brk {b:3d} dTT {d.mean():+.4f}")
    # gap-gated variant on rev_w
    for gap in (0.0, 0.02, 0.05, 0.10):
        s = f = b = 0
        dd = []
        for key, g in df.groupby("key"):
            g = g.sort_values("prank")
            if len(g) < 2:
                continue
            a, b0 = g.iloc[0], g.iloc[1]
            sw = (np.isfinite(a.rev_w) and np.isfinite(b0.rev_w)
                  and b0.rev_w - a.rev_w > 0.05 and a.modcos - b0.modcos <= gap)
            if sw:
                s += 1
                f += int(b0.tt > a.tt + 1e-9)
                b += int(b0.tt < a.tt - 1e-9)
            dd.append((b0.tt - a.tt) if sw else 0.0)
        print(f"  rev_w + gap<={gap:.2f}: swaps {s:3d} fix {f:3d} brk {b:3d} dTT {np.mean(dd):+.4f}")
    # oracle: always swap
    dd = [b.tt - a.tt for _, g in df.groupby("key") if len(g) >= 2
          for a, b in [(g.sort_values("prank").iloc[0], g.sort_values("prank").iloc[1])]]
    print(f"  always-swap: dTT {np.mean(dd):+.4f}  fix/brk "
          f"{sum(1 for x in dd if x > 1e-9)}/{sum(1 for x in dd if x < -1e-9)}")
    # gaps where rev beats the control
    rows = []
    for key, g in df.groupby("key"):
        g = g.sort_values("prank")
        if len(g) >= 2:
            rows.append((g.iloc[1].rev_w - g.iloc[0].rev_w, g.iloc[1].tt - g.iloc[0].tt))
    r = pd.DataFrame(rows, columns=["drev", "dtt"]).dropna()
    print(f"  corr(drev, dTT) over rank1/2: {r.drev.corr(r.dtt):+.3f} (n {len(r)}), "
          f"share drev>0.05 {float((r.drev > 0.05).mean()):.3f}")
