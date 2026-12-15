"""r14_pick.py - final-pick calculator for CASMI26 (board: MRR@25 on InChIKey14).

Input : a small CSV (name, public_score, n_r1_changed, n_tail_changed, slots, family)
Output: a table sorted by P(private > copy), the best PAIR, and the model's checks.

Board model
-----------
400 hidden lists, ~125 public / 275 private.  Score = mean over 400 lists of 1/r
(r = rank of the true InChIKey14 in that list, 0 if absent).
One rank-1 <-> rank-2 flip changes one list by 0.5 MRR, i.e. 0.004 public, 0.001818
private.  A rank-1 change that rescues an absent truth is worth 1.0 (two units);
we keep the 0.5 unit and let the absent->1 case be the w=+2 tail of the same model.

Rank-1 changes (n_r1_changed)
-----------------------------
Each changed list has a ternary outcome  W(+1) / N(0) / L(-1)  in flip units.
Prior: Dirichlet(3, 5, 13) = the combined history record for rank-1 swap/lock arms
(2 wins, 12 ties, 4 losses).  Alternative prior ("stage"): the board's own
E180X / NPX on-off contrast - both stages are worth +0.005 = +1.25 public flips
(TASK_R14_NPX), which is direct evidence that rank-1 modules on THIS base are
slightly positive; encoded as (2.6, 2.4, 4.0) after shrinking the 333-list
contrast by 4.
Public observation: the rounded delta fixes the net flips; the +-0.001 rounding
window is enumerated exactly (all integer nets whose true delta can produce it).
Private count: k ~ Hypergeometric(400, n1, 275); net ~ ternary sum over k lists.

Tail-only changes (n_tail_changed)
----------------------------------
Rank distribution over the 400 lists is calibrated to three board facts:
  score 0.531 ; dp (inserts at 2/4/6) = -0.013 ; an_swap: only 106/655 lists are
  "strong" (lib_max>=0.825), and in the weak group the truth is rank 1 or absent.
It predicts dpt (inserts at 23/24/25) = -0.0002, inside the +-0.001 rounding
window of its observed 0.000 - an out-of-sample check the model passes.
Inserting k outsiders at slots S pushes a truth at rank r>=S down by #{s<=r}
(off the list at r+c>25).  A displaced list loses 1/r (0.04 at rank 23, 0.08 at
rank 2); forcing a truth off rank 25 costs its whole 1/25.  Weak lists cost 0.
A tail-only arm therefore has a large P(tie) only while no private list holds a
truth that deep.

Self-tests (run with --selftest, also executed on every run):
  copy (n1=0, nt=0, d=0)              -> P(win)=0, P(tie)=1
  n1=10 (=3 public), d=+0.004         -> P(win) > 0.6
  n1=3, d=+0.004                      -> 0.2 < P(win) < 0.6  (too few to constrain)
  n1=0, nt=400 @ 23-25, d=0 (dpt)     -> P(win) < 0.15, P(tie) > 0.05
  n1=0, nt=400 @ 2/4/6, d=-0.013 (dp) -> P(win) < 0.05
  monotonicity in the public delta, dpt cost << dp cost, and every +-0.004
  at 30/100 changed lists sits inside its same-size jitter band.
"""
from __future__ import annotations

import argparse
import csv
import math
import os
import sys

import numpy as np

# --------------------------------------------------------------------------- #
# board constants
# --------------------------------------------------------------------------- #
N = 400
NPUB = 125
NPRIV = 275
V_FLIP = 0.5                     # per-list MRR of a rank-1 <-> rank-2 flip
FLIP_PUB = V_FLIP / NPUB         # 0.004
FLIP_PRIV = V_FLIP / NPRIV       # 0.0018182
ROUND = 0.001                    # |true delta - rounded delta| for two 3-dp scores
SCORE_COPY = 0.531
DP_DELTA = -0.013
SLOTS_DP = (2, 4, 6)
G_STRONG = 106.0 / 655.0         # an_swap: strong lists = 106/655

HERE = os.path.dirname(os.path.abspath(__file__))
INPUT = os.path.join(HERE, "r14_pick_input.csv")


# --------------------------------------------------------------------------- #
# rank distribution, calibrated to the board
# --------------------------------------------------------------------------- #
def _pzip(alpha: float) -> np.ndarray:
    r = np.arange(2, 26, dtype=float)
    w = r ** (-alpha)
    return w / w.sum()


def _disp(p: np.ndarray, slots) -> float:
    """Expected per-list score delta of inserting outsiders at `slots` (rank 2..25)."""
    r = np.arange(2, 26, dtype=float)
    c = np.zeros_like(r)
    for s in slots:
        c += (r >= s)
    new = np.where(r + c <= 25, 1.0 / (r + c), 0.0)
    return float((p * (new - 1.0 / r)).sum())


def calibrate(g: float = G_STRONG) -> dict:
    """Solve the Zipf exponent so g*disp(2,4,6) == dp's measured -0.013."""
    lo, hi = -2.0, 6.0
    f = lambda a: g * _disp(_pzip(a), SLOTS_DP) - DP_DELTA
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if f(lo) * f(mid) <= 0:
            hi = mid
        else:
            lo = mid
    alpha = 0.5 * (lo + hi)
    p = _pzip(alpha)
    e1 = float((p / np.arange(2, 26)).sum())
    return dict(alpha=alpha, p=p, g=g, e1=e1,
                f1=SCORE_COPY - g * e1,          # rank-1 hit rate
                absent=1.0 - (SCORE_COPY - g * e1) - g,
                dp_cost=g * _disp(p, SLOTS_DP))


# --------------------------------------------------------------------------- #
# rank-1 change model
# --------------------------------------------------------------------------- #
def hyper_pmf(k: int, n: int, good: int, draws: int) -> float:
    """P(K=k) for K ~ Hypergeometric(N=n, good, draws)."""
    from math import comb
    if k < 0 or k > min(good, draws) or draws - k > n - good:
        return 0.0
    return comb(good, k) * comb(n - good, draws - k) / comb(n, draws)


def net_pmf(k: int, w: float, l: float) -> np.ndarray:
    """Distribution of the net (#W - #L) over k ternary lists. Index = net+k."""
    n = 1.0 - w - l
    if k <= 14:                                    # exact
        dist = np.array([1.0])
        for _ in range(k):
            dist = np.convolve(dist, [l, n, w])
        return dist
    mu = k * (w - l)                               # normal, continuity corrected
    var = k * max(w + l - (w - l) ** 2, 1e-9)
    sd = math.sqrt(var)
    x = np.arange(-k, k + 1)
    cdf = 0.5 * (1.0 + np.vectorize(math.erf)((x + 0.5 - mu) / (sd * math.sqrt(2))))
    cdf_lo = 0.5 * (1.0 + np.vectorize(math.erf)((x - 0.5 - mu) / (sd * math.sqrt(2))))
    d = np.clip(cdf - cdf_lo, 0.0, None)
    return d / d.sum()


def rounding_nets(delta_round: float):
    """All integer nets whose true delta can be reported as `delta_round`.

    The score is rounded to 3 dp, so the true delta lies in
    [delta_round-0.001, delta_round+0.001]; each admissible integer net gets the
    fraction of that window it covers (usually one, sometimes two).
    """
    lo = (delta_round - ROUND) / FLIP_PUB
    hi = (delta_round + ROUND) / FLIP_PUB
    out = []
    for m in range(math.floor(lo) - 1, math.ceil(hi) + 1):
        overlap = min(hi, m + 0.5) - max(lo, m - 0.5)
        if overlap > 1e-9:
            out.append((m, overlap / (hi - lo)))
    if not out:
        out = [(int(round(delta_round / FLIP_PUB)), 1.0)]
    return out


PRIORS = {
    "history": (3.0, 5.0, 13.0),   # 2W / 12T / 4L, rank-1 swap/lock arms
    "stage": (2.6, 2.4, 4.0),      # E180X+NPX on/off = +1.25 flips, shrunk 4x
    "coin": (1.0, 1.0, 2.0),       # uninformative fair coin
}


def posterior_grid(prior: str, n1: int, delta_round: float, ngrid: int = 61):
    """Grid posterior over (w, l) for the per-changed-list outcome.
    Returns the 2-D grids W, L and the normalised posterior weight."""
    a, b, c = PRIORS[prior]
    ws = np.linspace(0.002, 0.948, ngrid)
    ls = np.linspace(0.002, 0.948, ngrid)
    W, L = np.meshgrid(ws, ls, indexing="ij")
    ok = (W + L) < 0.999
    dens = np.where(ok, (W ** (a - 1)) * (L ** (b - 1)) * ((1 - W - L) ** (c - 1)), 0.0)
    dens = dens / dens.sum()

    nets = rounding_nets(delta_round) if n1 > 0 else [(0, 1.0)]
    # public changed lists K ~ Hypergeometric(400, n1, 125)
    kpub = [(k, hyper_pmf(k, N, n1, NPUB)) for k in range(0, min(n1, NPUB)) if hyper_pmf(k, N, n1, NPUB) > 1e-9]
    lik = np.zeros_like(W)
    for m, wm in nets:
        lm = np.zeros_like(W)
        for k, pk in kpub:
            mu = k * (W - L)
            var = np.maximum(k * (W + L - (W - L) ** 2), 1e-6)
            sd = np.sqrt(var)
            lo = (m - 0.5)
            hi = (m + 0.5)
            lm += pk * 0.5 * (np.vectorize(math.erf)((hi - mu) / (sd * math.sqrt(2)))
                              - np.vectorize(math.erf)((lo - mu) / (sd * math.sqrt(2))))
        lik += wm * lm
    post = dens * np.maximum(lik, 1e-12)
    post = post / post.sum()
    return W, L, post


# --------------------------------------------------------------------------- #
# tail model
# --------------------------------------------------------------------------- #
def tail_model(slots, cal: dict, resc: float = 0.0) -> dict:
    """Distribution of the private score delta from tail insertions.

    J = number of private lists holding a truth at rank >= min(slots)
        ~ Binomial(275, p_deep).
    A displaced list loses its 1/r (or the whole of 1/25 if forced off).
    `resc` would price the chance the inserted outsider IS the truth (that list
    gains instead of losing); the tail-insert record is 0 wins in 11 arms, so it
    is priced at 0 and the DP contrast then holds exactly by construction.
    """
    if not slots:
        return dict(p_deep=0.0, p_tie=1.0, mean=0.0, loss=0.0, win=0.0, per_list=0.0)
    p = cal["p"]
    g = cal["g"]
    r = np.arange(2, 26, dtype=float)
    smin = min(slots)
    m = r >= smin
    allp = g * p                                   # unconditional over 400 lists
    p_deep = float(allp[m].sum())
    # per displaced list: mean loss (positive number) and mean rescue gain
    c = np.zeros_like(r)
    for s in slots:
        c += (r >= s)
    new = np.where(r + c <= 25, 1.0 / (r + c), 0.0)
    loss_tab = np.where(m, 1.0 / r - new, 0.0)     # positive = score lost
    w = allp * m
    mean_loss = float((w * loss_tab).sum() / max(w.sum(), 1e-12))
    # rescue: the outsider takes rank s_min, truth was absent -> gain 1/s_min
    resc_gain = float((w * (1.0 / smin)).sum() / max(w.sum(), 1e-12))
    p_tie = (1.0 - p_deep) ** NPRIV
    return dict(p_deep=p_deep, p_tie=p_tie, mean=-(1 - resc) * mean_loss + resc * resc_gain,
                loss=mean_loss, win=resc_gain, per_list=p_deep * mean_loss)


# --------------------------------------------------------------------------- #
# one row -> probabilities
# --------------------------------------------------------------------------- #
def row_probs(n1, nt, delta, slots, cal, prior: str = "coin"):
    """Return dict(P_win, P_tie, P_loss, mean, sd) for one variant vs the copy."""
    tm = tail_model(slots, cal) if nt > 0 else dict(p_deep=0.0, p_tie=1.0, mean=0.0, loss=0.0, win=0.0)
    Wp, Lp, post = posterior_grid(prior, n1, delta) if n1 > 0 else (None, None, None)

    # private changed lists
    if n1 > 0:
        kpriv = [(k, hyper_pmf(k, N, n1, NPRIV)) for k in range(0, min(n1, NPRIV) + 1)]
        kpriv = [(k, p) for k, p in kpriv if p > 1e-12]
    else:
        kpriv = [(0, 1.0)]

    # tail: J ~ Binomial(275, p_deep), and the shift is linear in J.
    # per = expected per-displaced-list delta (rescue folded in), so J*per is the
    # private score delta in per-list MRR units (before /NPRIV).
    per = -(1.0 - 0.02) * tm["loss"] + 0.02 * tm["win"]

    pwin = ptie = ploss = 0.0
    mean = 0.0
    var = 0.0
    if n1 == 0:
        # no rank-1 movement: only the tail moves the score, and it moves it as
        # one lump, so P(tie) is exactly P(J=0) and per decides the sign.
        ptie = tm["p_tie"]
        if per > 1e-12:
            pwin = 1.0 - ptie
        elif per < -1e-12:
            ploss = 1.0 - ptie
        mean = per * tm["p_deep"]
        return dict(P_win=pwin, P_tie=ptie, P_loss=ploss,
                    mean=mean, sd=0.0, tail=mean)

    # mixed: rank-1 net + tail lump, J truncated to its 1e-10 quantile range
    from scipy.stats import binom
    jlo = max(0, int(binom.ppf(1e-10, NPRIV, tm["p_deep"])))
    jhi = min(NPRIV, int(binom.ppf(1 - 1e-10, NPRIV, tm["p_deep"])) + 1)
    js = [(j, float(binom.pmf(j, NPRIV, tm["p_deep"]))) for j in range(jlo, jhi + 1)]
    sj = sum(p for _, p in js)
    js = [(j, p / sj) for j, p in js]

    # average the ternary model over the posterior grid (coarse subgrid)
    idx = np.argsort(post.ravel())[::-1][:225]
    Wf = Wp.ravel()[idx]
    Lf = Lp.ravel()[idx]
    Pf = post.ravel()[idx]
    Pf = Pf / Pf.sum()
    for w, l, pw in zip(Wf, Lf, Pf):
        for k, pk in kpriv:
            d = net_pmf(k, float(w), float(l))
            nets = np.arange(-k, k + 1)
            for j, pj in js:
                tot = nets * V_FLIP + j * per        # per-list MRR units
                wt = pw * pk * pj
                m_gt = tot > 1e-12
                pwin += wt * d[m_gt].sum()
                ptie += wt * d[np.abs(tot) < 1e-12].sum()
                mean += wt * float((d * tot).sum())
                var += wt * float((d * tot ** 2).sum())
    ploss = max(0.0, 1.0 - pwin - ptie)
    mean /= NPRIV
    sd = math.sqrt(max(var / NPRIV ** 2 - mean ** 2, 0.0))
    return dict(P_win=pwin, P_tie=ptie, P_loss=ploss, mean=mean, sd=sd, tail=0.0)


# --------------------------------------------------------------------------- #
# jitter control
# --------------------------------------------------------------------------- #
def jitter_control(n1: int, draws: int = 200, seed: int = 7) -> dict:
    """Same number of changed lists, random direction, fit-selected on public.

    The skill's rule: an arm must beat a random-jitter control drawn on the same
    grid.  The grid here is "which lists move and which way": k = n1*125/400
    public lists flipping rank 1<->2 at random (+-0.004 each).  `draws` sign
    assignments; the *best* over the draws is the control a fit-selected arm has
    to beat.
    """
    rng = np.random.default_rng(seed)
    k = max(1, int(round(n1 * NPUB / N)))
    nets = rng.binomial(k, 0.5, size=draws) * 2 - k
    deltas = nets * FLIP_PUB
    return dict(mean=float(deltas.mean()), sd=float((k ** 0.5) * FLIP_PUB),
                p95=float(np.percentile(deltas, 95)),
                best=float(deltas.max()), n_pub=k, draws=draws)


def jitter_vs(n1: int, delta: float) -> dict:
    """Does this arm's observed public delta beat a same-size jitter control?

    The gate is fit-selection: the control is the *best* of `draws` random sign
    assignments on the same grid, so an arm has to clear `best`, not just `p95`.
    """
    j = jitter_control(n1)
    return dict(p95=j["p95"], best=j["best"],
                clears=bool(delta > j["best"]), inside=bool(abs(delta) <= j["p95"]))


# --------------------------------------------------------------------------- #
# pair
# --------------------------------------------------------------------------- #
def pair_prob(pa: float, pb: float, rho: float) -> float:
    """P(at least one of the two picks is strictly above the copy).

    Uses the model's own marginal win probabilities, joined by a Gaussian
    copula, so a tie (already excluded from P_win) can never count as a win.
    """
    from scipy.stats import multivariate_normal, norm
    rho = min(0.999, max(-0.999, rho))
    za, zb = norm.ppf(max(1e-9, 1.0 - pa)), norm.ppf(max(1e-9, 1.0 - pb))
    cov = [[1.0, rho], [rho, 1.0]]
    both_fail = float(multivariate_normal(mean=[0.0, 0.0], cov=cov).cdf([za, zb]))
    return max(pa, pb, 1.0 - both_fail)


def shared_rho(a: dict, b: dict) -> float:
    """Correlation of two private deltas through the lists they both change.

    If every changed list contributed an independent outcome with a shared
    per-list component, corr = |S_a n S_b| / sqrt(|S_a||S_b|); with near-total
    nesting that is sqrt(min/max).  Same family -> 1 (one bet, not two).
    """
    fa, fb = a.get("family", ""), b.get("family", "")
    sa, sb = a.get("slots") or (), b.get("slots") or ()
    na, nb = max(a.get("n1") or 0, 1), max(b.get("n1") or 0, 1)
    if fa and fa == fb:
        return 1.0
    if sa and sb and tuple(sa) == tuple(sb):
        return 1.0                      # same insertions -> same displacement
    if (a.get("nt") or 0) > 0 or (b.get("nt") or 0) > 0:
        return 0.0                      # tail arms displace disjoint lists
    return math.sqrt(min(na, nb) / max(na, nb))


# --------------------------------------------------------------------------- #
# input
# --------------------------------------------------------------------------- #
def load(path: str):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for rec in csv.DictReader(f):
            def num(key, cast=float):
                v = (rec.get(key) or "").strip()
                return cast(v) if v not in ("", "nan", "None") else None
            slots = None
            sv = (rec.get("slots") or "").strip()
            if sv:
                slots = tuple(int(x) for x in sv.split(","))
            rows.append(dict(name=(rec.get("name") or "").strip(),
                             public=num("public_score"),
                             n1=num("n_r1_changed", int),
                             nt=num("n_tail_changed", int),
                             slots=slots,
                             family=(rec.get("family") or "").strip(),
                             note=(rec.get("note") or "").strip()))
    return rows


# --------------------------------------------------------------------------- #
# self-tests
# --------------------------------------------------------------------------- #
def selftest(cal: dict):
    ok = []

    copy = row_probs(0, 0, 0.0, None, cal)
    assert copy["P_win"] == 0.0 and copy["P_tie"] == 1.0, copy
    ok.append("copy -> P(win)=0, P(tie)=1")

    # "+0.004 public and 3 changed lists": 3 changed *public* lists. The CSV
    # counts over all 400 (the audits do); public is 125/400 of the board, so
    # 3 public changed == 10 of the 400.
    v = row_probs(10, 0, 0.004, None, cal)
    assert v["P_win"] > 0.60, v
    ok.append("n_r1=10 (=3 public), d=+0.004 -> P(win)=%.3f" % v["P_win"])

    v3 = row_probs(3, 0, 0.004, None, cal)
    assert 0.2 < v3["P_win"] < 0.6, v3["P_win"]
    ok.append("n_r1=3 (total), d=+0.004 -> P(win)=%.3f" % v3["P_win"])

    dpt = row_probs(0, 400, 0.0, (23, 24, 25), cal)
    assert dpt["P_win"] < 0.15 and dpt["P_tie"] > 0.05, dpt
    ok.append("dpt -> P(win)=%.3f P(tie)=%.3f" % (dpt["P_win"], dpt["P_tie"]))

    dp = row_probs(0, 400, -0.013, (2, 4, 6), cal)
    assert dp["P_win"] < 0.05, dp
    ok.append("dp  -> P(win)=%.3f" % dp["P_win"])

    a = row_probs(30, 0, 0.0, None, cal)["P_win"]
    b = row_probs(30, 0, 0.004, None, cal)["P_win"]
    c = row_probs(30, 0, -0.004, None, cal)["P_win"]
    assert b > a > c, (a, b, c)
    ok.append("monotone in public delta: %.3f > %.3f > %.3f" % (b, a, c))

    cdp = abs(cal["dp_cost"])
    cdpt = abs(cal["g"] * _disp(cal["p"], (23, 24, 25)))
    assert cdpt < cdp / 5, (cdp, cdpt)
    ok.append("dpt cost %.5f << dp cost %.5f (%.0fx)" % (cdpt, cdp, cdp / max(cdpt, 1e-12)))

    assert abs(cal["f1"] + cal["g"] * cal["e1"] - SCORE_COPY) < 1e-9
    ok.append("rank model reproduces 0.531 with rank-1 hit rate %.3f" % cal["f1"])

    j = jitter_control(30, draws=200)
    ok.append("jitter control (n1=30): mean %+.4f p95 %+.4f best %+.4f over %d draws"
              % (j["mean"], j["p95"], j["best"], j["draws"]))
    for n1, d in ((30, 0.004), (30, -0.004), (100, 0.0)):
        jj = jitter_vs(n1, d)
        assert jj["inside"], (n1, d, jj)
    ok.append("+-0.004 at 30/100 changed lists sits inside the same-size jitter p95")
    return ok


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=INPUT)
    ap.add_argument("--prior", default="coin", choices=list(PRIORS))
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--csv", default=os.path.join(HERE, "r14_pick_table.csv"))
    args = ap.parse_args()

    cal = calibrate()
    print("calibration: alpha=%.3f rank1=%.3f absent=%.3f strong=%.3f tail_mass=%.4f"
          % (cal["alpha"], cal["f1"], cal["absent"], cal["g"], cal["g"] * cal["e1"]))
    print("             dp(2/4/6)=%+.4f  dpt(23/24/25)=%+.5f"
          % (cal["dp_cost"], cal["g"] * _disp(cal["p"], (23, 24, 25))))
    for line in selftest(cal):
        print("  test:", line)

    rows = load(args.input)
    out = []
    for r in rows:
        r = dict(r)
        if r["n1"] is None or r["public"] is None:
            r["P_win"] = r["P_tie"] = r["P_loss"] = float("nan")
            r["mean"] = r["sd"] = 0.0
        else:
            nt = r["nt"] or 0
            slots = r["slots"] if nt > 0 else None
            if nt > 0 and not slots:
                slots = SLOTS_DP
            p = row_probs(r["n1"], nt, r["public"] - SCORE_COPY, slots, cal, args.prior)
            r.update(p)
        out.append(r)

    # random-jitter control on the same grid for every arm that changes anything
    for r in out:
        if r["n1"] is None or r["public"] is None:
            r["jit"] = None
            continue
        nchg = (r["n1"] or 0) + (r["nt"] or 0)
        if nchg <= 0:
            r["jit"] = dict(p95=0.0, best=0.0, clears=False, inside=True)
            continue
        r["jit"] = jitter_vs(nchg, r["public"] - SCORE_COPY)

    known = [r for r in out if not math.isnan(r["P_win"])]
    known.sort(key=lambda r: -r["P_win"])
    unknown = [r for r in out if math.isnan(r["P_win"])]

    hdr = "%-12s %7s %6s %6s %6s %7s %7s %7s %8s %7s %5s  %s"
    print("\n" + hdr % ("name", "public", "n_r1", "n_tl", "slots", "P(win)", "P(tie)", "P(loss)",
                       "E[dpriv]", "bar", "vs", "note"))
    for r in known + unknown:
        slots = ",".join(str(s) for s in r["slots"]) if r["slots"] else "-"
        if math.isnan(r["P_win"]):
            print(hdr % (r["name"], "-" if r["public"] is None else "%.3f" % r["public"],
                         "-" if r["n1"] is None else r["n1"],
                         "-" if r["nt"] is None else r["nt"], slots,
                         "  n/a", "  n/a", "  n/a", "     n/a", "  n/a", "-", r["note"]))
        else:
            j = r["jit"]
            if j is None:
                flag = "-"
            elif (r["n1"] or 0) + (r["nt"] or 0) == 0:
                flag = "copy"
            elif j["clears"]:
                flag = "OUT%+.3f" % (r["public"] - SCORE_COPY)
            else:
                flag = "in"
            print(hdr % (r["name"], "%.3f" % r["public"], r["n1"], r["nt"] or 0, slots,
                         "%.3f" % r["P_win"], "%.3f" % r["P_tie"], "%.3f" % r["P_loss"],
                         "%+.5f" % r["mean"], "  n/a" if j is None else "%+.3f" % j["best"],
                         flag, r["note"]))

    # best pair among ranked rows, E180X/NPX ablations and copies excluded
    cand = [r for r in known if r["n1"] > 0 and r["family"] not in ("e180x", "npx", "copy", "c30")]
    best = None
    if len(cand) >= 2:
        for i in range(len(cand)):
            for j in range(i + 1, len(cand)):
                rho = shared_rho(cand[i], cand[j])
                p = pair_prob(cand[i]["P_win"], cand[j]["P_win"], rho)
                if best is None or p > best[0]:
                    best = (p, cand[i]["name"], cand[j]["name"], rho)
    print("\nbest pair:", "n/a (fewer than two ranked candidates)" if best is None else
          "%s + %s  P(at least one > copy) = %.3f  (rho=%.1f)" % (best[1], best[2], best[0], best[3]))

    if cand:
        rows2 = sorted(cand, key=lambda r: -r["P_win"])
        print("pick rule: submit the two rows with the highest P(win); a copy has P(win)=0, so it is")
        print("           only the fallback when no ranked candidate exists.")
        for r in rows2[:3]:
            print("   candidate %-8s P(win)=%.3f  P(tie)=%.3f  E[dpriv]=%+.5f" %
                  (r["name"], r["P_win"], r["P_tie"], r["mean"]))

    with open(args.csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["name", "public_score", "n_r1_changed", "n_tail_changed", "slots",
                    "P_private_gt_copy", "P_private_eq_copy", "P_private_lt_copy",
                    "E_delta_private", "jitter_bar", "beats_jitter", "note"])
        for r in known + unknown:
            j = r.get("jit")
            w.writerow([r["name"], r["public"], r["n1"], r["nt"],
                        ",".join(str(s) for s in r["slots"]) if r["slots"] else "",
                        "" if math.isnan(r["P_win"]) else "%.4f" % r["P_win"],
                        "" if math.isnan(r["P_win"]) else "%.4f" % r["P_tie"],
                        "" if math.isnan(r["P_win"]) else "%.4f" % r["P_loss"],
                        "" if math.isnan(r["P_win"]) else "%+.6f" % r["mean"],
                        "" if j is None else "%.4f" % j["best"],
                        "" if j is None else ("copy" if (r["n1"] or 0) + (r["nt"] or 0) == 0
                                              else ("yes" if j["clears"] else "no")), r["note"]])
    print("\nwrote", args.csv)


if __name__ == "__main__":
    main()
