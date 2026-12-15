"""AN-SLOTS step 3: tables, confidence conditioning and paired bootstrap for the SIM slot bench."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
RULES = ["base", "slots1", "slots2", "slots3", "shipped5", "slots7",
         "rank1_13579", "rank1_12468", "rank1_12345"]


def mrr(r):
    r = np.asarray(r, float)
    return float(np.mean(np.where((r >= 1) & (r <= 25), 1 / np.maximum(r, 1), 0.0)))


def boot(a, b, n_boot=4000, seed=0):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = len(a)
    idx = rng.integers(0, n, (n_boot, n))
    d = (a[idx] - b[idx]).mean(1)
    return dict(mean=float(a.mean() - b.mean()), lo95=float(np.quantile(d, .025)),
                hi95=float(np.quantile(d, .975)), p_le0=float((d <= 0).mean()))


def table(df, scen):
    print(f"\n== {scen}  n={len(df)}  base top1={float((df.base_rank == 1).mean()):.4f}  "
          f"base MRR@25={mrr(df.base_rank):.5f}  truth in base25={int(df.base_rank.between(1, 25).sum())}")
    base = df.base_rank.values
    rows = []
    for name in RULES:
        r = df["r_" + name].values
        rows.append(dict(rule=name, MRR=mrr(r), top1=float((r == 1).mean()),
                         fix1=int(((base != 1) & (r == 1)).sum()),
                         brk1=int(((base == 1) & (r != 1)).sum()),
                         lost25=int(((base >= 1) & (base <= 25) & (r == 0)).sum()),
                         n_new=float(df.n_new.mean())))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    for name in ["slots2", "slots3", "slots7", "rank1_12468"]:
        s = boot(df["r_" + name].values, df.r_base.values)
        q = boot(df["r_" + name].values, df.r_shipped5.values)
        print(f"  {name:12s} vs base ΔMRR={s['mean']:+.5f} [{s['lo95']:+.5f},{s['hi95']:+.5f}]"
              f" | vs shipped5 ΔMRR={q['mean']:+.5f} [{q['lo95']:+.5f},{q['hi95']:+.5f}]")
    return t


def confidence(df):
    print("\n-- confidence conditioning (SIM): P(base rank-1 | bucket) and analogue tier top-1")
    d = df[df.status == "ok"].copy()
    d["gap_frac"] = d.gap / d.top1_score.clip(lower=1e-9)
    for col, bins in [("top1_cos", [0, .5, .65, .8, .9, 1.01]),
                      ("n_agree", [0, 1, 2, 3, 5]),
                      ("gap_frac", [-.01, .1, .25, .5, 1.01])]:
        out = []
        for lo, hi in zip(bins[:-1], bins[1:]):
            m = (d[col] > lo) & (d[col] <= hi)
            if m.sum():
                out.append(dict(bucket=f"({lo:.2f},{hi:.2f}]", n=int(m.sum()),
                                base_rank1=float((d.loc[m, "base_rank"] == 1).mean()),
                                base_mrr=mrr(d.loc[m, "base_rank"]),
                                truth_tier1=float((d.loc[m, "truth_rank"] == 1).mean()),
                                truth_tier5=float((d.loc[m, "truth_rank"].between(1, 5)).mean()),
                                new_has_truth=float(d.loc[m, "truth_rank_new"].between(1, 5).mean())))
        print(f"\n {col}")
        print(pd.DataFrame(out).to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nhigh-confidence subset: base rank-1 rate vs all")
    for desc, m in [("all fired", d.n_new > 0),
                    ("cos>=0.65 & agree>=1", (d.top1_cos >= .65)),
                    ("cos>=0.65 & agree>=3", (d.top1_cos >= .65) & (d.n_agree >= 3)),
                    ("cos>=0.8 & agree>=3", (d.top1_cos >= .8) & (d.n_agree >= 3)),
                    ("gap_frac>=0.5", d.gap_frac >= .5),
                    ("gap_frac>=0.5 & cos>=0.65", (d.gap_frac >= .5) & (d.top1_cos >= .65))]:
        s = d[m]
        if len(s):
            print(f"  {desc:30s} n={len(s):4d} base_rank1={float((s.base_rank==1).mean()):.3f} "
                  f"truth_tier1={float((s.truth_rank==1).mean()):.3f} "
                  f"truth_new<=5={float(s.truth_rank_new.between(1,5).mean()):.3f}")


if __name__ == "__main__":
    names = sys.argv[1:] or ["an_slots_score_warm.json"]
    for name in names:
        j = json.loads((W / name).read_text())
        df = pd.DataFrame(j["rows"])
        scen = Path(name).stem.replace("an_slots_score_", "")
        table(df, scen)
        confidence(df)
