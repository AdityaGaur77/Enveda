"""V11-TNP: pick recipe + epoch from the cv arms (select half only), gate on the report half.

pick(prep, {"A": cvA_dir, "B": cvB_dir}) -> dict(go, recipe, epoch, table, ...)
Rule: best mean RR on the SELECT half over (recipe, epoch >= 1); GO if it beats ep0 on the select half by >= 0.005
and the REPORT half paired delta vs ep0 is > 0 with its bootstrap 5% quantile > -0.01.
"""
import json
from pathlib import Path

import numpy as np


def _rr(d, tag):
    f = Path(d) / f"eval_{tag}.npz"
    return np.load(f)["rr"] if f.exists() else None


def pick(prep, arms, min_gain=0.005, n_boot=2000):
    half = np.load(Path(prep) / "slates.npz")["half"]
    enp = np.load(Path(prep) / "slates.npz")["is_enp"].astype(bool)
    base = _rr(next(iter(arms.values())), "ep0")
    n = len(base); half, enp = half[:n], enp[:n]
    sel, rep = half == 0, half == 1
    rows = []
    for r, d in arms.items():
        b0 = _rr(d, "ep0")
        assert b0 is not None and abs(b0.mean() - base.mean()) < 2e-3, "ep0 must match across arms"  # fp16 GPU noise: 1e-4
        e = 1
        while (x := _rr(d, f"ep{e}")) is not None:
            rows.append(dict(recipe=r, epoch=e, sel=float(x[sel].mean()), rep=float(x[rep].mean()),
                             enp=float(x[enp].mean()) if enp.any() else float("nan"), all=float(x.mean())))
            e += 1
    b = dict(sel=float(base[sel].mean()), rep=float(base[rep].mean()), enp=float(base[enp].mean()) if enp.any() else float("nan"),
             all=float(base.mean()))
    out = dict(base=b, table=rows, go=False, recipe=None, epoch=0)
    if not rows:
        return out
    best = max(rows, key=lambda z: z["sel"])
    x = _rr(arms[best["recipe"]], f"ep{best['epoch']}")
    dlt = (x - base)[rep]
    rng = np.random.default_rng(20261213)
    boots = np.array([dlt[rng.integers(0, len(dlt), len(dlt))].mean() for _ in range(n_boot)])
    out.update(recipe=best["recipe"], epoch=best["epoch"], sel_gain=best["sel"] - b["sel"], rep_gain=float(dlt.mean()),
               rep_ci90=[float(np.quantile(boots, .05)), float(np.quantile(boots, .95))],
               rank1_rep=dict(rescue=int(((x == 1) & (base < 1))[rep].sum()), broke=int(((x < 1) & (base == 1))[rep].sum())))
    out["go"] = bool(out["sel_gain"] >= min_gain and out["rep_gain"] > 0 and out["rep_ci90"][0] > -0.01)
    return out


if __name__ == "__main__":
    import sys
    print(json.dumps(pick(sys.argv[1], dict(a.split("=") for a in sys.argv[2:])), indent=1))
