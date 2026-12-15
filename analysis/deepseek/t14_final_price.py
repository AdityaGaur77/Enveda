"""t14_final_price.py - T14_FINAL pick pricing (12-13).

Question: for wcap / wca / tnc (all 0.543) and the 12-13/12-14 queued tests,
which is most likely best on the PRIVATE part (275 of 400 lists), and which 2
finals to select once the queue scores land.

Structure (verified from the notebook cell diffs, analysis/deepseek/work/t14_cells.txt):
  every candidate shares p531s's arm-a 15-swap core and (except p531s itself)
  the r2w arm-b 15+15 swap core; each variant only ADDS or REMOVES whole
  rank-1<->2 swaps on lists the others do not touch, except tnc/tnw whose
  packed e160 cell swaps V11 -> V11-TNP (fusion-level, touches all 400 lists
  and can re-decide the fire set) and wcn/wcn50 whose appended neon17 cell is
  KEEP1 (rank-1 identical by assertion, tails only).

So, vs slot-1 = X, a candidate Y that is a pure superset/subset on rank-1
writes has  Y_priv = X_priv + I  with I carried ONLY by Y's extra fire lists.
Those lists are disjoint from X's fire lists, so I is independent of X's own
net A vs the copy.  Then exactly:
    max(X, Y) = A + I^+                       (Kaggle keeps the better of the 2)
    P(max > copy) = P(A > 0) + P(A <= 0, I > -A)
    E[max] - E[X] = E[I^+]                    (the slot-2 option value)
A and I are computed from the r14_pick posterior (public rounded delta ->
per-fire W/N/L posterior -> private ternary net over a hypergeometric draw).

Usage: python analysis/deepseek/t14_final_price.py
Writes: analysis/deepseek/work/t14_final_price.txt
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r14_pick as R  # noqa: E402

OUT = os.path.join(HERE, "work", "t14_final_price.txt")
COPY = 0.531            # p531s, the plain public copy (1,301 teams tie here)
W = 0.5                 # one rank-1<->2 flip in MRR on one list


def hyp_pmf(k, n, good, draws):
    return R.hyper_pmf(k, n, good, draws)


def net_priv_pmf(n1, d_pub, prior, top=280):
    """pmf of the private ternary net (in flips) for n1 fires given public delta."""
    if n1 <= 0:
        return {0: 1.0}
    Wp, Lp, post = R.posterior_grid(prior, n1, d_pub)
    idx = np.argsort(post.ravel())[::-1][:top]
    Wf, Lf, Pf = Wp.ravel()[idx], Lp.ravel()[idx], post.ravel()[idx]
    Pf = Pf / Pf.sum()
    ks = [(k, hyp_pmf(k, R.N, n1, R.NPRIV)) for k in range(0, min(n1, R.NPRIV) + 1)]
    ks = [(k, p) for k, p in ks if p > 1e-12]
    out = {}
    for w, l, pw in zip(Wf, Lf, Pf):
        for k, pk in ks:
            d = R.net_pmf(k, float(w), float(l))
            for j, v in enumerate(d):
                if v < 1e-14:
                    continue
                net = j - k
                out[net] = out.get(net, 0.0) + pw * pk * v
    s = sum(out.values())
    return {k: v / s for k, v in out.items()}


def combine(pmf_a, pmf_b):
    out = {}
    for a, pa in pmf_a.items():
        for b, pb in pmf_b.items():
            out[a + b] = out.get(a + b, 0.0) + pa * pb
    return out


def stats(pmf):
    mean = sum(k * v for k, v in pmf.items())
    var = sum(k * k * v for k, v in pmf.items()) - mean ** 2
    epos = sum(k * v for k, v in pmf.items() if k > 0)
    ppos = sum(v for k, v in pmf.items() if k > 0)
    ptie = pmf.get(0, 0.0)
    return mean, math.sqrt(max(var, 0.0)), epos, ppos, ptie


def flip_score(flips):
    return flips * V_FLIP_PRIV


V_FLIP_PRIV = W / 275.0     # private score per net flip
V_FLIP_PUB = W / 125.0


def fmt(pmf, name, scale=V_FLIP_PRIV):
    mean, sd, epos, ppos, ptie = stats(pmf)
    return (name, mean * scale, sd * scale, epos * scale, ppos, ptie)


def main():
    lines = []
    say = lines.append

    say("T14_FINAL price  (public 125 / private 275, one flip = %.5f pub = %.5f priv)"
        % (V_FLIP_PUB, V_FLIP_PRIV))
    say("model: r14_pick.py posterior (coin/stage/history), exact private ternary nets")
    say("")

    # ------------------------------------------------------------------ part 1
    say("[1] absolute: P(private > 0.531 copy) for the scored candidates")
    say("    fires = rank-1<->2 swaps written vs the copy (cell-diff caps; all bind)")
    scored = [
        ("r2w",  0.539, 45, "arm a 15 + b-nonweak 15 + b-weak 15"),
        ("wcap", 0.543, 75, "r2w + b caps 30/30"),
        ("wca",  0.543, 85, "wcap + arm-a cap 25"),
        ("tnc",  0.543, 85, "wca + V11-TNP in e160 (all-400 lever, not priceable as fires)"),
    ]
    for prior in ("coin", "stage", "history"):
        row = []
        for nm, pub, n1, _ in scored:
            pmf = net_priv_pmf(n1, pub - COPY, prior)
            _, _, _, ppos, ptie = stats(pmf)
            row.append("%s P>=%.3f Ptie=%.3f" % (nm, ppos, ptie))
        say("    %-8s %s" % (prior, "  ".join(row)))
    say("")
    for nm, pub, n1, note in scored:
        pmf = net_priv_pmf(n1, pub - COPY, "coin")
        mean, sd, epos, ppos, ptie = stats(pmf)
        say("    %-5s n=%3d d=%+.3f  P(priv>copy)=%.3f  P(tie)=%.3f  E[dpriv]=%+.5f  sd=%.5f  E[I+]own=%.5f  (%s)"
            % (nm, n1, pub - COPY, ppos, ptie, mean * V_FLIP_PRIV, sd * V_FLIP_PRIV,
               epos * V_FLIP_PRIV, note))
    say("")

    say("[1b] slot-1 marginal lookup for queue outcomes: P(priv > copy) by (fires, public delta)")
    say("     fires = swaps written vs the copy; coin prior (stage in brackets)")
    grid = [(46, "wcg if guard keeps ~58% of b"), (50, "wcg 15+17+17"), (75, "wcap / wcn / px base"),
            (85, "wca / tnc"), (95, "wc50n / wc50w"), (103, "wc50 r5-rate"), (115, "wc50 cap arith"),
            (110, "wcu r5-rate low"), (140, "wcu wide")]
    for n1, lab in grid:
        for d, dlab in ((0.012, "+3 flips=0.543"), (0.016, "+4 flips=0.547"), (0.008, "+2 flips=0.539")):
            pmf = net_priv_pmf(n1, d, "coin")
            pmf2 = net_priv_pmf(n1, d, "stage")
            _, _, _, ppos, _ = stats(pmf)
            _, _, _, ppos2, _ = stats(pmf2)
            say("     n=%3d (%-18s) d=%+.3f (%-13s) P=%.3f (%.3f)" % (n1, lab, d, dlab, ppos, ppos2))
    say("")

    # ------------------------------------------------------------------ part 2
    say("[2] slot-2 option value vs slot-1 = wcap (disjoint-increment candidates only)")
    say("    E[max(wcap, X)] - E[wcap] = E[I^+] exactly (I = X's extra fires' private net)")
    pmf_cap = net_priv_pmf(75, 0.012, "coin")
    p_cap = sum(v for k, v in pmf_cap.items() if k > 0)

    increments = [
        # name, n_inc scenarios [(n, label, prior)], d_pub scenarios [(d, label)]
        ("wca",   [(10, "arm-a 16-25 (cap arith)")],
                  [(0.0, "board tie x2")]),
        ("wc50n", [(0, "v69 reach"), (8, "r5 rate")],
                  [(0.0, "if ties wcap"), (0.004, "if +1 flip"), (-0.004, "if -1 flip")]),
        ("wc50w", [(0, "v69 reach"), (20, "r5 rate")],
                  [(0.0, "if ties wcap"), (0.004, "if +1 flip"), (-0.004, "if -1 flip")]),
        ("wc50",  [(0, "v69 reach"), (28, "r5 rate")],
                  [(0.0, "if ties wcap"), (0.004, "if +1 flip"), (-0.004, "if -1 flip")]),
        ("wcu",   [(0, "v69 reach"), (35, "r5 rate (68-110 total)")],
                  [(0.0, "if ties wcap"), (0.004, "if +1 flip"), (-0.004, "if -1 flip")]),
        ("wcg",   [(0, "no-transfer (removed all neutral)"), (25, "r5 transfer: 1 hurt/10 low-ratio")],
                  [(0.0, "if ties wcap"), (0.004, "if +1 flip"), (-0.004, "if -1 flip")]),
    ]
    for nm, ns, ds in increments:
        for n, nlab in ns:
            for d, dlab in ds:
                if n == 0:
                    say("    %-6s n=%2d (%-24s) d=%+.3f (%-12s) -> I=0, pair = wcap alone, option 0"
                        % (nm, n, nlab, d, dlab))
                    continue
                pmf_i = net_priv_pmf(n, d, "coin")
                mean, sd, epos, ppos, ptie = stats(pmf_i)
                # pair: P(max > copy) and P(added mass)
                added = 0.0
                pmax = 0.0
                for a, pa in pmf_cap.items():
                    if a > 0:
                        pmax += pa
                    else:
                        pin = sum(v for k, v in pmf_i.items() if k > -a)
                        pmax += pa * pin
                        added += pa * pin
                say("    %-6s n=%2d (%-24s) d=%+.3f (%-12s) P(I>0)=%.3f E[I+]=%+.5f sd=%.5f | P(pair>copy)=%.3f (+%.3f vs wcap %.3f)"
                    % (nm, n, nlab, d, dlab, ppos, epos * V_FLIP_PRIV, sd * V_FLIP_PRIV,
                       pmax, added, p_cap))
    say("")

    # ------------------------------------------------------------------ part 3
    say("[3] not priceable as disjoint increments (flagged, decided by their queue score)")
    say("    tnc : TNP re-decides the e160 fusion on all 400 lists -> the fire SET can move;")
    say("          r5 price -0.33 units [CI -0.77, -0.03] (eval_tnp1), board tie twice (tnw=r2w, tnc=wca).")
    say("          Select only if it OUTSCORES wca/wcap on public.")
    say("    wcn / wcn50 : rank-1 set == wcap/wc50 by the neon KEEP1 asserts (fail-closed ->")
    say("          byte-identical on error). Tails only; public twin of the cell = +0.001 on 0.531.")
    say("          Option value <= 0.0005 (tiny sigma); wastes the slot if neon fails.")
    say("    px  : r5 reach 0 (no example at rank 1), board-only; fires 0 -> byte-identical to wcap.")
    say("          Select only if its log shows eligible > 0 AND it outscores wcap.")
    say("    wc50g / wc50ng / wcg15 : guard + wider caps mix a nonnegative removal with the")
    say("          unpriced 31-50 band; read them as wcg-or-wc50 whichever sign their score shows.")
    say("")

    # ------------------------------------------------------------------ part 4
    say("[4] jitter controls for the increments (SKILL_RULE CONTROL; from the priced JSONs)")
    say("    nonweak core 7 fires +2.0 units, jitter p95 +1.5, p 0.042 (n1_leakfree_san.json)")
    say("    weak 15->30   2 fires -0.5 units, jitter p95 0.0, p 1.00 (t13_caps.json)")
    say("    caps 30->50+  0 fires, degenerate control, p 1.00 (t13_caps.json)")
    say("    guard 2.0     drops 10/24: +0.5 units, jitter p95 0.0, p 0.047 vs random-drop (c13_c)")
    say("    guard 1.5     drops 6/24:  +0.5 units, p 0.10 (c13_c)")
    say("    r2w weak 15   0/0/15, p 0.80 (n1_leakfree_san.json)")
    say("    arm-a whole   9 fires 0 fix/1 hurt, -0.0238 units (c13_c2.json)")
    say("")

    text = "\n".join(lines) + "\n"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").write(text)
    print(text)


if __name__ == "__main__":
    main()
