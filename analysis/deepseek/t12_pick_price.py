"""t12_pick_price.py - T12_PICK final-pick pricing (12-12).

Question: for the 0.539 ties (r2w, r2x, wlg, wa25) and r2b (0.535), estimate
P(private > private of r2w), and pick 2 final submissions.

Model: analysis/deepseek/r14_pick.py, reused unchanged, applied at the
*increment* level.  Reference = p531r2w.  Every candidate differs from r2w only
in which rank-1<->2 swaps its cell-41 `sel` line writes, and the extra swaps sit
on lists that r2w does not touch.  So the private score difference between a
candidate and r2w is carried only by the increment's lists: no shared variance,
no correlation correction, P(X > r2w) = P(net of the increment > 0).

Fire counts over the 400 hidden lists (cell-41 caps, all of which bind):
  arm a  (ICE-blind)              cap 15
  arm b  non-weak (ICE/GL covered) cap 15  -> 30 in r2x/wcap
  arm b  weak (pos-only covered)   cap 15  -> 30 in wcap
Region-rate cross-check from the leak-free r5 bench (116 clean lists):
  non-weak 4/4 = 7/24 = 29%  -> x130 hidden non-weak = 38 (> cap 15, binds)
  3/4 add-on   = 2/24 =  8%  -> x130 = 11  (r2x non-weak 45 > cap 30, binds)
  weak fires   = 15/81 = 19% -> x270 hidden weak   = 50 (> cap 15, binds)
so the cap arithmetic reproduces: r2w = 15+15+15 = 45, r2x = 15+30+15 = 60,
wa25 = 25+15+15 = 55, wcap = 15+30+30 = 75, r2b = 15+15+0 = 30.

Usage:  python analysis/deepseek/t12_pick_price.py [--npub 125]
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r14_pick as R  # noqa: E402

BASE = 0.539            # p531r2w public
COPY = 0.531            # p531s, the family's base

# name, public, fires(a, b_nonweak, b_weak), note
CAND = [
    ("r2w",  0.539, (15, 15, 15), "reference: arm a + non-weak 4/4 + weak 4/4"),
    ("r2x",  0.539, (15, 30, 15), "arm b relaxed to 3/4 on non-weak, cap 30 (superset of r2w)"),
    ("wa25", 0.539, (25, 15, 15), "arm-a cap 15->25 (10 extra blind-list swaps)"),
    ("wlg",  0.539, (15, 15, 15), "lib guard .825->.90 (adds lists w/ lib in [.825,.90))"),
    ("wcap", None,  (15, 30, 30), "arm-b caps 15->30 in both strata (never submitted)"),
    ("r2b",  0.535, (15, 15, 0),  "r2w minus the 15 weak swaps"),
]

# extra fires each candidate has beyond r2w (the priced increment)
INC = {
    "r2x":  15,   # cap 30 - cap 15 on the non-weak arm (3/4 superset, margin-reranked)
    "wa25": 10,   # cap 25 - cap 15 on arm a
    "wlg":  2,    # point estimate 0..6, sensitivity printed below
    "wcap": 30,   # (30-15) non-weak + (30-15) weak
    "r2b":  15,   # the 15 weak swaps r2b does not write (priced with d_pub = -0.004)
}
D_PUB = {"r2x": 0.0, "wa25": 0.0, "wlg": 0.0, "wcap": 0.0, "r2b": COPY + 0.004 - BASE}

PRIORS = ["coin", "stage", "history"]
# coin  : symmetric, tie-heavy.  This *is* the measured posterior: every
#         increment's leak-free record is 0 fix / 0 hurt / k neutral.
# stage : diffuse W/N/L, the widest sign uncertainty the board allows.
# history: pessimistic bound - a fire is likelier to hurt than help, which the
#         leak-free bench contradicts for these arms but the public board cannot.


def set_split(npub: int):
    R.NPUB = npub
    R.NPRIV = R.N - npub
    R.FLIP_PUB = R.V_FLIP / R.NPUB
    R.FLIP_PRIV = R.V_FLIP / R.NPRIV


def kpriv(n1: int):
    ks = [(k, R.hyper_pmf(k, R.N, n1, R.NPRIV)) for k in range(0, min(n1, R.NPRIV) + 1)]
    ks = [(k, p) for k, p in ks if p > 1e-11]
    s = sum(p for _, p in ks)
    return [(k, p / s) for k, p in ks]


def inc_stats(n1: int, d_pub: float, prior: str, top: int = 240):
    """P(X > r2w), P(tie), P(<), E[d], E[max(d,0)], sd over the private lists."""
    if n1 <= 0:
        return dict(pwin=0.0, ptie=1.0, ploss=0.0, mean=0.0, emax=0.0, sd=0.0)
    Wp, Lp, post = R.posterior_grid(prior, n1, d_pub)
    idx = np.argsort(post.ravel())[::-1][:top]
    Wf, Lf, Pf = Wp.ravel()[idx], Lp.ravel()[idx], post.ravel()[idx]
    Pf = Pf / Pf.sum()
    pwin = ptie = ploss = mean = var = emax = 0.0
    for w, l, pw in zip(Wf, Lf, Pf):
        for k, pk in kpriv(n1):
            d = R.net_pmf(k, float(w), float(l))
            x = np.arange(-k, k + 1) * R.V_FLIP / R.NPRIV
            wt = pw * pk
            pwin += wt * d[x > 1e-12].sum()
            ptie += wt * d[np.abs(x) < 1e-12].sum()
            mean += wt * float((d * x).sum())
            emax += wt * float((d * np.maximum(x, 0.0)).sum())
            var += wt * float((d * x ** 2).sum())
    ploss = max(0.0, 1.0 - pwin - ptie)
    return dict(pwin=pwin, ptie=ptie, ploss=ploss, mean=mean, emax=emax,
                sd=math.sqrt(max(var - mean ** 2, 0.0)),
                kpriv=n1 * R.NPRIV / R.N)


def pub_int(n1: int, q=0.90):
    if n1 <= 0:
        return (0, 0, 0.0)
    ps = [R.hyper_pmf(k, R.N, n1, R.NPUB) for k in range(0, min(n1, R.NPUB) + 1)]
    c = np.cumsum(ps)
    lo = int(np.searchsorted(c, (1 - q) / 2))
    hi = min(len(ps) - 1, int(np.searchsorted(c, 1 - (1 - q) / 2)))
    return (lo, hi, n1 * R.NPUB / R.N)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npub", type=int, default=125)
    a = ap.parse_args()
    set_split(a.npub)
    cal = R.calibrate()
    print("split public %d / private %d | flip = %.5f pub, %.5f priv | rank model a=%.3f f1=%.3f absent=%.3f g=%.3f"
          % (R.NPUB, R.NPRIV, R.FLIP_PUB, R.FLIP_PRIV, cal["alpha"], cal["f1"], cal["absent"], cal["g"]))

    print("\n[T1] fire ledger over the 400 hidden lists (rank-1<->2 swaps written)")
    print("     %-5s %7s %5s %5s %5s %6s %7s %s" % ("var", "public", "a", "b-nw", "b-w", "fires", "inc", "note"))
    for nm, pub, f, note in CAND:
        tot = sum(f)
        inc = "ref" if nm == "r2w" else ("n/a" if pub is None else "%+d" % (tot - 45))
        print("     %-5s %7s %5d %5d %5d %6d %7s %s"
              % (nm, "-" if pub is None else "%.3f" % pub, f[0], f[1], f[2], tot, inc, note))

    print("\n[T2] absolute: P(private of the variant > private of the 0.531 copy)")
    print("     %-5s %5s %6s %6s %6s %9s %9s %8s" %
          ("var", "n1", "P>copy", "P=tie", "P<copy", "E[d]", "E[max]", "sd"))
    for nm, pub, f, _ in CAND:
        if pub is None:
            continue
        s = inc_stats(sum(f), pub - COPY, "coin")
        print("     %-5s %5d %6.3f %6.3f %6.3f %+9.5f %+9.5f %8.5f"
              % (nm, sum(f), s["pwin"], s["ptie"], s["ploss"], s["mean"], s["emax"], s["sd"]))

    print("\n[T2b] absolute P(> 0.531 copy) under the three priors (the public delta alone is")
    print("      inside the jitter control, so the prior choice is the real spread)")
    for prior in ("stage", "coin", "history"):
        line = []
        for nm, pub, f, _ in CAND:
            if pub is None:
                continue
            s = inc_stats(sum(f), pub - COPY, prior)
            line.append("%s %.3f" % (nm, s["pwin"]))
        print("      %-7s %s" % (prior, "  ".join(line)))

    print("\n[T3] pairwise vs r2w  (increment = only the lists the two sel lines differ on)")
    print("     %-5s %5s %6s %6s %6s %9s %9s %8s %s" %
          ("var", "n_inc", "P>r2w", "P=tie", "P<r2w", "E[d]", "E[max]", "sd", "k_priv"))
    for prior in PRIORS:
        print("     -- prior %-8s %s" % (prior, R.PRIORS[prior]))
        for nm in ("r2x", "wa25", "wlg", "wcap", "r2b"):
            n1, d = INC[nm], D_PUB[nm]
            s = inc_stats(n1, d, prior)
            print("     %-5s %5d %6.3f %6.3f %6.3f %+9.5f %+9.5f %8.5f %6.1f"
                  % (nm, n1, s["pwin"], s["ptie"], s["ploss"], s["mean"], s["emax"], s["sd"], s["kpriv"]))

    print("\n[T4] r2x increment sensitivity (n_inc 2..15; 15 = cap arithmetic, 11 = region rate)")
    for n1 in (2, 7, 11, 15):
        for prior in ("coin", "stage"):
            s = inc_stats(n1, 0.0, prior)
            lo, hi, mu = pub_int(n1)
            print("     r2x n=%2d %-5s P>r2w=%.3f P=tie=%.3f E[max]=%+.5f sd=%.5f  pub lists %.1f [%d,%d]"
                  % (n1, prior, s["pwin"], s["ptie"], s["emax"], s["sd"], mu, lo, hi))

    print("\n[T5] wlg sensitivity (guard .825->.90; the band is not measurable leak-free)")
    for n1 in (0, 1, 2, 3, 6):
        if n1 == 0:
            print("     wlg n= 0: byte-identical to r2w -> P(priv>r2w)=0, pair value 0")
            continue
        s = inc_stats(n1, 0.0, "coin")
        print("     wlg n=%2d: P>r2w=%.3f P=tie=%.3f E[d]=%+.5f E[max]=%+.5f sd=%.5f"
              % (n1, s["pwin"], s["ptie"], s["mean"], s["emax"], s["sd"]))

    print("\n[T6] split sensitivity (public fraction)")
    for npub in (125, 133):
        set_split(npub)
        row = []
        for nm in ("r2x", "wa25", "r2b"):
            s = inc_stats(INC[nm], D_PUB[nm], "coin")
            row.append("%s P=%.3f E[max]=%+.5f" % (nm, s["pwin"], s["emax"]))
        print("     npub=%3d npriv=%3d | %s" % (R.NPUB, R.NPRIV, "  ".join(row)))

    set_split(a.npub)
    print("\n[T6b] jitter: what a same-size random sign assignment produces on public")
    for n1, d in ((45, 0.008), (30, 0.004), (15, 0.0), (10, 0.0)):
        j = R.jitter_vs(n1, d)
        print("     n1=%2d delta_pub=%+.3f -> p95=%+.4f best_of_draws=%+.4f  clears=%s inside=%s"
              % (n1, d, j["p95"], j["best"], j["clears"], j["inside"]))

    print("\n[T7] slot-2 ranking by E[max(r2w, X)] (what 'keeps the better of the 2' buys)")
    rows = []
    for nm in ("r2x", "wa25", "wlg", "wcap", "r2b"):
        s = inc_stats(INC[nm], D_PUB[nm], "coin")
        rows.append((s["emax"], nm, s))
    for emax, nm, s in sorted(rows, reverse=True):
        print("     %-5s n_inc=%2d  P>r2w=%.3f  E[d]=%+.5f  sd=%.5f  E[max]=%+.5f"
              % (nm, INC[nm], s["pwin"], s["mean"], s["sd"], emax))


if __name__ == "__main__":
    main()
