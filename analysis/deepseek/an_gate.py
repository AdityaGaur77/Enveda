"""AN-COLD gate analysis: combine warm + cold deployed runs, evaluate cheap gates.

Reads work/analog_deployed_w4.json (warm) and work/an_cold_enveda.json (cold; add an_cold2 later),
computes the 5-slot mrr delta per molecule, then asks whether a gate on the retrieval statistics that
the notebook already has before scoring -- top-1 neighbour modified cosine and anchor count -- keeps the
cold gain and removes harm.

Run: py -3.14 -X utf8 analysis/deepseek/an_gate.py [--extra an_cold2.json]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
Q = 796 / 897
ARM = "rank_m5_amean"          # deployed arm: same-adduct, cos**4, sum, lambda=0.5
TAU = (0.0, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9)
NMIN = (0, 1, 2, 3, 5)


def m(r):
    r = np.asarray(r, float)
    return np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)


def load(name):
    d = json.loads((W / name).read_text())
    df = pd.DataFrame(d["rows"]).set_index("key")
    df["delta"] = m(df[ARM]) - m(df.rank_model)
    df["base_m"] = m(df.rank_model)
    df["arm_m"] = m(df[ARM])
    # analog_deployed_score applies --pow to the stored modcos, so the row field is cos**4
    df["cos1"] = np.where(df.truth_top1_modcos > 0, df.truth_top1_modcos ** 0.25, 0.0)
    return df


def run_gate(df, tau, nmin):
    g = (df.cos1 >= tau) & (df.n_analog >= nmin) & (df.n_analog > 0)
    got = np.where(g, df.delta, 0.0)
    harm = int((got < 0).sum())
    harmed_all = int((df.delta < 0).sum())
    return dict(n=int(g.sum()), total=float(got.sum()), mean=float(got.mean()),
                mrr5=float(df.base_m.mean() + got.mean()), harm=harm, harmed_all=harmed_all,
                kept=float(got.sum() / df.delta.sum()) if df.delta.sum() > 0 else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra", default="")
    a = ap.parse_args()

    dfs = {"warm": load("analog_deployed_w4.json"), "cold": load("an_cold_enveda.json")}
    if a.extra:
        dfs[a.extra.replace(".json", "")] = load(a.extra)

    print("scenario summary (deployed arm", ARM, ", pow 4)")
    for name, df in dfs.items():
        print(f"  {name:12s} n={len(df):3d} base_mrr5={df.base_m.mean():.5f} arm_mrr5={df.arm_m.mean():.5f} "
              f"net_delta={df.delta.mean():+.5f} gain_conv={0.4 * Q * df.arm_m.mean():+.5f} "
              f"harm={int((df.delta < 0).sum()):2d} gain={int((df.delta > 0).sum()):2d}")

    for name, df in dfs.items():
        print(f"\n--- {name}: retrieval stats")
        print("  top1 cosine quantiles", df.cos1.quantile([0, .1, .25, .5, .75, .9, 1]).round(3).to_dict())
        print("  n_analog", df.n_analog.value_counts().sort_index().to_dict())
        print("  harm by cos1 bin:", df.assign(bin=pd.cut(df.cos1, [-.01, 0, .6, .7, .8, .9, 1.01]))
              .groupby("bin", observed=True).apply(lambda x: f"{int((x.delta < 0).sum())}/{len(x)}", include_groups=False).to_dict())

    print("\ngate grid: rows = tau (top-1 cosine >=), cols = n_anchors >=")
    for name, df in dfs.items():
        print(f"\n--- {name} (ungated total delta {df.delta.sum():.3f}, harmed {int((df.delta < 0).sum())})")
        print("  tau\\nmin " + "".join(f"{n:>22d}" for n in NMIN))
        for tau in TAU:
            row = []
            for nmin in NMIN:
                r = run_gate(df, tau, nmin)
                row.append(f"{r['total']:+.2f}/{r['n']:3d}/h{r['harm']}")
            print(f"  {tau:4.2f}   " + "".join(f"{x:>22s}" for x in row))

    # pick a deployable gate and show per-scenario detail
    for tau, nmin in ((0.60, 0), (0.65, 0), (0.70, 0), (0.60, 2), (0.65, 2), (0.70, 2)):
        print(f"\n=== gate top1>={tau:.2f} & n>={nmin}")
        for name, df in dfs.items():
            r = run_gate(df, tau, nmin)
            print(f"  {name:12s} kept {r['n']:3d}/100 total {r['total']:+.4f} mean {r['mean']:+.4f} "
                  f"mrr5 {r['mrr5']:.4f} kept_gain {r['kept']:.2f} harmed {r['harm']} (ungated {r['harmed_all']})")


if __name__ == "__main__":
    main()
