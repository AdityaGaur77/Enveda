"""t12_pick.py - final-pick analysis for 12-12 (T12_PICK).

Question: for the 0.539 ties (r2w, r2x, wlg, wa25) and r2b (0.535), estimate
P(private > private of r2w) from fire counts, and pick 2.

Model: analysis/deepseek/r14_pick.py (unchanged math), reused at the *increment*
level.  Reference = p531r2w.  Each candidate differs from r2w only by which
rank-1<->2 swaps its cell-41 `sel` line writes, so the pairwise score difference
is carried by the increment's lists (privately ~275/400 of them), never by the
shared 45.

Fire counts over the 400 hidden lists come from the shipped cell-41 code:
  arm a (ICE-blind) cap 15, arm b non-weak (ICE-covered, 4/4) cap 15,
  arm b weak (ICE-covered, lib<.825, pos-only, 4/4) cap 15.
Caps bind (evidence in the report), so the counts are the caps.

Usage:  py -3.11 analysis/deepseek/t12_pick.py [--npub 125]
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

PE = math.sqrt(2.0 / math.pi)

# --------------------------------------------------------------------------- #
# candidates: (name, public, arm_a, b_nonweak, b_weak, note)
# counts = hidden rank-1 changes over the 400 lists (caps from cell 41)
# --------------------------------------------------------------------------- #
BASE = 0.539  # p531r2w public
CAND = [
    dict(name="r2w",  public=0.539, a=15, b=15, w=15,
         note="reference: core(a15+b15) + weak 4/4 cap15"),
    dict(name="r2x",  public=0.539, a=15, b=30, w=15,
         note="+3/4 votes on non-weak, b cap 30"),
    dict(name="wa25", public=0.539, a=25, b=15, w=15,
         note="arm-a cap 15->25"),
    dict(name="wlg",  public=0.539, a=15, b=15, w=15, extra=0.0,
         note="lib guard .825->.90 (adds 0-6 eligible lists, see report)"),
    dict(name="wcap", public=None, a=15, b=30, w=30,
         note="b caps 15->30 both strata (unscored)"),
    dict(name="r2b",  public=0.535, a=15, b=15, w=0,
         note="r2w minus the 15 weak swaps"),
]

PRIORS = list(R.PRIORS) + ["sparse", "leakfree"]
R.PRIORS["sparse"] = (1.2, 1.2, 7.0)      # w=l=0.13, tie 0.74 (sparse-fire bracket)
R.PRIORS["leakfree"] = (3.0, 1.5, 14.0)   # w=0.16, l=0.08: the fire record is 5W/1L



def set_split(npub: int):
    R.NPUB = npub
    R.NPRIV = R.N - npub
    R.FLIP_PUB = R.V_FLIP / R.NPUB
    R.FLIP_PRIV = R.V_FLIP / R.NPRIV


def kpriv_dist(n1: int):
    """P(K=k) for the private changed lists, K ~ Hypergeom(400, n1, NPRIV)."""
    ks = [(k, R.hyper_pmf(k, R.N, n1, R.NPRIV)) for k in range(0, min(n1, R.NPRIV) + 1)]
    ks = [(k, p) for k, p in ks if p > 1e-11]
    s = sum(p for _, p in ks)
    return [(k, p / s) for k, p in ks]


def increment_stats(n1: int, d_pub: float, prior: str, top: int = 225):
    """Distribution of the private score difference X - r2w for an increment of
    n1 hidden rank-1 swaps whose public net is d_pub.

    Returns P(>0), P(=0), P(<0), E[d], E[max(d,0)], sd."""
    if n1 <= 0:
        return dict(pwin=0.0, ptie=1.0, ploss=0.0, mean=0.0, emax=0.0, sd=0.0,
                    kpub=0.0, kpriv=0.0)
    Wp, Lp, post = R.posterior_grid(prior, n1, d_pub)
    idx = np.argsort(post.ravel())[::-1][:top]
    Wf, Lf, Pf = Wp.ravel()[idx], Lp.ravel()[idx], post.ravel()[idx]
    Pf = Pf / Pf.sum()
    kp = kpriv_dist(n1)
    pwin = ptie = ploss = mean = var = emax = 0.0
    for w, l, pw in zip(Wf, Lf, Pf):
        for k, pk in kp:
            d = R.net_pmf(k, float(w), float(l))
            nets = np.arange(-k, k + 1)
            x = nets * R.V_FLIP / R.NPRIV          # private score units
            wt = pw * pk
            pwin += wt * d[x > 1e-12].sum()
            ptie += wt * d[np.abs(x) < 1e-12].sum()
            mean += wt * float((d * x).sum())
            emax += wt * float((d * np.maximum(x, 0.0)).sum())
            var += wt * float((d * x ** 2).sum())
    ploss = max(0.0, 1.0 - pwin - ptie)
    mean /= 1.0
    sd = math.sqrt(max(var - mean ** 2, 0.0))
    # expected number of public / private changed lists (hypergeometric means)
    return dict(pwin=pwin, ptie=ptie, ploss=ploss, mean=mean, emax=emax, sd=sd,
                kpub=n1 * R.NPUB / R.N, kpriv=n1 * R.NPRIV / R.N)


def pub_k_interval(n1: int, q=0.90):
    """Central q-interval of the number of public lists an increment touches."""
    if n1 <= 0:
        return (0, 0)
    ks, ps = [], []
    for k in range(0, min(n1, R.NPUB) + 1):
        p = R.hyper_pmf(k, R.N, n1, R.NPUB)
        ks.append(k)
        ps.append(p)
    c = np.cumsum(ps)
    lo = ks[int(np.searchsorted(c, (1 - q) / 2))]
    hi = ks[min(len(ks) - 1, int(np.searchsorted(c, 1 - (1 - q) / 2)))]
    return (lo, hi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npub", type=int, default=125)
    args = ap.parse_args()
    set_split(args.npub)
    cal = R.calibrate()

    print("split: public %d / private %d (flip = %.5f public, %.5f private)"
          % (R.NPUB, R.NPRIV, R.FLIP_PUB, R.FLIP_PRIV))
    print("rank model: alpha=%.3f rank1=%.3f absent=%.3f strong=%.3f"
          % (cal["alpha"], cal["f1"], cal["absent"], cal["g"]))

    # ---------------------------------------------------------------- absolute
    print("\n== absolute (vs the 0.531 copy): n1 = all rank-1 swaps the variant writes")
    hdr = "%-6s %7s %5s %7s %7s %7s %7s %8s %8s"
    print(hdr % ("var", "public", "n1", "P>copy", "P=tie", "P<copy", "E[d]", "E[max]", "jit bar"))
    for c in CAND:
        n1 = c["a"] + c["b"] + c["w"]
        if c["public"] is None:
            print(hdr % (c["name"], "-", n1, "n/a", "n/a", "n/a", "n/a", "n/a", "n/a"))
            continue
        d = c["public"] - 0.531
        s = increment_stats(n1, d, "coin")
        j = R.jitter_vs(n1, d)["best"]
        print(hdr % (c["name"], "%.3f" % c["public"], n1, "%.3f" % s["pwin"], "%.3f" % s["ptie"],
                     "%.3f" % s["ploss"], "%+.5f" % s["mean"], "%+.5f" % s["emax"], "%+.3f" % j))

    # ---------------------------------------------------------------- pairwise
    print("\n== pairwise vs r2w: increment = the lists where the two `sel` lines differ")
    print("   (P>r2w = P(private of the variant > private of r2w); d_pub = its public net)")
    hdr2 = "%-6s %6s %8s %6s %6s  %s"
    for prior in PRIORS:
        print("\n-- prior '%s' %s" % (prior, R.PRIORS[prior]))
        print(hdr2 % ("var", "n_inc", "d_pub", "P>r2w", "P=tie", "P<r2w  E[d]      E[max]    sd       k_pub(90%)   k_priv"))
        for c in CAND:
            if c["name"] == "r2w":
                continue
            if c["name"] == "r2b":
                n_inc, d = -(c["w"] - 15) * -1, 0.535 - BASE   # removes the 15 weak swaps
                n_inc = 15
            elif c["name"] == "r2x":
                n_inc, d = c["b"] - 15, c["public"] - BASE
            elif c["name"] == "wa25":
                n_inc, d = c["a"] - 15, c["public"] - BASE
            elif c["name"] == "wlg":
                n_inc, d = c.get("extra", 0.0), c["public"] - BASE
            elif c["name"] == "wcap":
                n_inc, d = (c["b"] - 15) + (c["w"] - 15), 0.0
            n_inc = int(round(n_inc))
            if n_inc == 0:
                print(hdr2 % (c["name"], 0, "%+.3f" % d, "0.000", "1.000",
                              "0.000  +0.00000  +0.00000  0.00000  -            -"))
                continue
            s = increment_stats(n_inc, d, prior)
            lo, hi = pub_k_interval(n_inc)
            print(hdr2 % (c["name"], n_inc, "%+.3f" % d, "%.3f" % s["pwin"], "%.3f" % s["ptie"],
                          "%.3f  %+.5f  %+.5f  %.5f  %d-%d (%.1f)  %.1f"
                          % (s["ploss"], s["mean"], s["emax"], s["sd"], lo, hi, s["kpub"], s["kpriv"])))

    # ------------------------------------------------------- sensitivity: wlg
    print("\n== wlg sensitivity (guard .825->.90 changes only unguarded-list membership)")
    for n in (0, 1, 2, 3, 6):
        if n == 0:
            print("  n_inc=0: byte-identical to r2w -> P(priv>r2w)=0")
            continue
        s = increment_stats(n, 0.0, "coin")
        print("  n_inc=%d: P>r2w=%.3f  P=tie=%.3f  E[d]=%+.5f  E[max]=%+.5f  k_priv=%.1f"
              % (n, s["pwin"], s["ptie"], s["mean"], s["emax"], s["kpriv"]))

    # ------------------------------------------------------- sensitivity: split
    for npub in (125, 133):
        set_split(npub)
        print("\n== split sensitivity npub=%d (npriv=%d)" % (npub, R.NPRIV))
        for nm, n_inc, d in (("r2x", 15, 0.0), ("wa25", 10, 0.0), ("r2b", 15, -0.004)):
            for prior in ("coin", "history", "stage"):
                s = increment_stats(n_inc, d, prior)
                print("   %-5s %-7s P>r2w=%.3f P=tie=%.3f E[d]=%+.5f E[max]=%+.5f"
                      % (nm, prior, s["pwin"], s["ptie"], s["mean"], s["emax"]))

    # ------------------------------------------------------- option-value table
    set_split(args.npub)
    print("\n== pick-2 option value under max-of-2 (E[max(r2w, X)] - E[r2w]), coin prior")
    for nm, n_inc, d in (("r2x", 15, 0.0), ("wa25", 10, 0.0), ("r2b", 15, -0.004),
                         ("wcap", 30, 0.0), ("wlg", 2, 0.0)):
        s = increment_stats(n_inc, d, "coin")
        print("   %-5s n_inc=%2d  P>r2w=%.3f  E[d]=%+.5f  sd=%.5f  E[max]=%+.5f"
              % (nm, n_inc, s["pwin"], s["mean"], s["sd"], s["emax"]))


if __name__ == "__main__":
    main()
