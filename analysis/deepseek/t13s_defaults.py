"""T13_SUBF step 7: the three obvious defaults get a price (blend, argmax, capacity-norm),
plus the reverse-direction control on both arms.  Nothing here is allowed to read truth."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/formula_eval"))
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import frag_rescore as frag  # noqa: E402
import t13s_price as P  # noqa: E402

B = pickle.load(open(W / "t13s_bench.pkl", "rb"))
Q, COV = B["Q"], B["cov"]
rr = P.rr
delta_of = P.delta_of


def cov_of(d):
    return np.asarray(COV[d["qk"]]["cov"], float)


def zlist(c):
    c = np.asarray(c, float)
    m = np.isfinite(c)
    out = np.full(len(c), -1e9)
    if m.sum() >= 2 and np.std(c[m]) > 0:
        out[m] = (c[m] - c[m].mean()) / c[m].std()
    return out


def units_of(orders):
    return float(sum(delta_of(d, o) for d, o in orders))


def halves(orders):
    f = sum(delta_of(d, o) for d, o in orders if d["h"] == 0)
    t = sum(delta_of(d, o) for d, o in orders if d["h"] == 1)
    return float(f), float(t)


def main():
    out = {}

    # ---------------------------------------------------------------- default 1: blend into the base sum
    print("== default 1: base + lam*z(coverage), full 1-25 re-sort")
    grid = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, -0.05, -0.1, -0.2, -0.3, -0.5, -1.0]
    rows = []
    for lam in grid:
        orders = []
        for d in Q:
            n = min(10, len(d["S"]))
            add = lam * zlist(cov_of(d)[:n])
            sc = np.asarray(d["base"][:n], float) + add
            idx = np.argsort(-sc, kind="stable")
            o = [d["S"][i] for i in idx] + d["S"][n:]
            orders.append((d, o))
        u = units_of(orders)
        f, t = halves(orders)
        rows.append(dict(lam=lam, units=u, fit=f, test=t))
        print("  lam %+0.2f units %+0.3f fit %+0.3f test %+0.3f" % (lam, u, f, t))
    out["blend"] = rows

    # ---------------------------------------------------------------- default 2: coverage argmax at rank 1
    print("\n== default 2: rank 1 = coverage argmax of the top 10")
    orders, nfire = [], 0
    for d in Q:
        c = cov_of(d)
        n = min(10, len(d["S"]))
        if len(d["S"]) < 2 or not np.isfinite(c[:n]).any():
            orders.append((d, list(d["S"])))
            continue
        j = int(np.nanargmax(np.where(np.isfinite(c[:n]), c[:n], -9)))
        if j == 0:
            orders.append((d, list(d["S"])))
            continue
        nfire += 1
        orders.append((d, [d["S"][j], d["S"][0]] + [s for i, s in enumerate(d["S"]) if i not in (0, j)]))
    f, t = halves(orders)
    print("  fires", nfire, "of", len(Q), "units %+0.3f fit %+0.3f test %+0.3f" % (units_of(orders), f, t))
    out["argmax1"] = dict(fires=nfire, units=units_of(orders), fit=f, test=t)

    # ---------------------------------------------------------------- default 3: capacity-normalised coverage
    print("\n== default 3: coverage / log1p(n_frag) as the 2-5 signal, and as rank-1 argmax")
    cache = {}
    nfr = {}
    for d in Q:
        v = []
        for s in COV[d["qk"]]["S"]:
            if s not in cache:
                lv = frag.fragment_levels(s) if s else None
                cache[s] = np.nan if lv is None else float(len(lv[1]) + len(lv[2]))
            v.append(cache[s])
        nfr[d["qk"]] = np.asarray(v, float)
    cap = {d["qk"]: cov_of(d) / np.log1p(nfr[d["qk"]]) for d in Q}
    P.cv = lambda d: cap[d["qk"]]
    P.COV = {d["qk"]: dict(COV[d["qk"]], cov=list(cap[d["qk"]])) for d in Q}
    rB = P.evaluate("B cap", P.Q2, P.order_B, [(x,) for x in (0.0, 0.005, 0.01, 0.02, 0.05)], "shuffle", draws=1000)
    rA = P.evaluate("A cap", P.Q2, P.order_A, [(t_, d_ * 0.0005) for t_ in (0.05, 0.1, 0.2) for d_ in (0, 1, 2, 5)],
                    "shuffle", draws=1000)
    print("  cap B", rB["best"], "p", round(rB["p_ge"], 3), "| cap A", rA["best"], "p", round(rA["p_ge"], 3))
    out["capB"], out["capA"] = rB["best"], rA["best"]

    # ---------------------------------------------------------------- reverse direction control
    print("\n== reverse: promote the LOWER-coverage candidate (2-5 reorder and rank-1 swap)")
    rev = {d["qk"]: -cov_of(d) for d in Q}
    P.cv = lambda d: rev[d["qk"]]
    P.COV = {d["qk"]: dict(COV[d["qk"]], cov=list(rev[d["qk"]])) for d in Q}
    gridB = [(x,) for x in (0.0, 0.01, 0.02, 0.05, 0.1)]
    gridA = [(t_, x) for t_ in (0.05, 0.1, 0.2) for x in (0.0, 0.01, 0.02)] + \
            [(t_, -x) for t_ in (0.05, 0.1, 0.2) for x in (0.01, 0.02)]
    rBr = P.evaluate("B rev", P.Q2, P.order_B, gridB, "shuffle", draws=1000)
    rAr = P.evaluate("A rev", P.Q2, P.order_A, gridA, "shuffle", draws=1000)
    print("  rev B", rBr["best"], "p95", round(rBr["ctrl_p95"], 3), "p", round(rBr["p_ge"], 3))
    print("  rev A", rAr["best"], "p95", round(rAr["ctrl_p95"], 3), "p", round(rAr["p_ge"], 3))
    out["revB"], out["revA"] = rBr, rAr

    json.dump(out, open(W / "t13s_defaults.json", "w"), indent=1, default=float)

    more = json.load(open(W / "t13s_more.json"))
    dflt = more["default(0.6,linear,5mDa,-2..3,2br)"]
    print("\nband gaps (default cfg):", dflt["band_gaps"])
    print("pos/zero/neg", dflt["band_gap_pos"], dflt["band_gap_zero"], dflt["band_gap_neg"],
          "| rank-1 breaks", dflt["break_1"])


if __name__ == "__main__":
    main()
