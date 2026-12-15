"""T13_SUBF step 3: price the two subformula-coverage arms on the 116-list r5-clean bench.

Arm A  rank-1 tie-break: swap 1<->2 when the incumbent window-z margin is <= tau and
       coverage(rank 2) - coverage(rank 1) >= delta.
Arm B  ranks 2-5 reorder: bubble a candidate at ranks 3-5 above an earlier rank 2-5 candidate
       only when its coverage gap is >= delta (rank 1 untouched, ranks 6-25 untouched).

Controls: signal-value shuffle inside the 5-window (1000 draws), placement jitter (same fire
count, random challenger / random 2-5 permutation, 1000 draws), SKILL_RULE random score jitter
(5 sigmas x 100 draws, fit-selected), md5 50/50 halves. Units = summed MRR@25 change.
"""
import json
import pickle
from collections import Counter

import numpy as np

import n1_leakfree as N

W = "analysis/deepseek/work"
B = pickle.load(open(f"{W}/t13s_bench.pkl", "rb"))
Q, COV = B["Q"], B["cov"]
MODELS = N.MODELS
BAD = {"", "C", "CC", "CCC"}
DRAWS = 1000
C41 = N.load_c41()


def cv(d):
    return np.asarray(COV[d["qk"]]["cov"], float)


def finite(x):
    return np.isfinite(x)


def rr(t):
    return 1.0 / t if 1 <= t <= 25 else 0.0


def truth_key(d):
    return d["keys"][d["t"] - 1] if d["t"] else None


def delta_of(d, order):
    """order = list of SMILES in the new top-25 order (a permutation of d['S'])."""
    tk = truth_key(d)
    if not tk:
        return 0.0
    keys2 = [d["keys"][d["S"].index(s)] for s in order]
    t1 = keys2.index(tk) + 1 if tk in keys2 else 0
    return rr(t1) - rr(d["t"])


def zwin(d):
    Z = {}
    for m in MODELS:
        zz = C41["_c2_z"](d["S"], d["raw"][m])
        Z[m] = np.array([zz[s] for s in d["S"]], float)
    return Z


def fused_margin(d):
    """e160-style fused window margin of rank 2 over rank 1 (neural-only proxy, as n1_leakfree)."""
    Z = zwin(d)
    return float(sum(N.LAM[m] * (Z[m][1] - Z[m][0]) for m in MODELS))


# ---------------------------------------------------------------- incumbent state (post-wcap proxy)
for d in Q:
    d["fused"] = fused_margin(d)
    lead, chal = d["S"][0], d["S"][1]
    rl = [d["raw"][m].get(lead, np.nan) for m in MODELS]
    rc = [d["raw"][m].get(chal, np.nan) for m in MODELS]
    d["votes"] = int(sum(x > y for x, y in zip(rc, rl))) if np.isfinite(rl + rc).all() else 0
    d["valid"] = bool(d["metric"][0] and d["metric"][1] and d["metric"][0] != d["metric"][1]
                      and chal not in BAD and lead not in BAD)
    d["z12"] = abs(d["fused"])

nonweak = [d for d in Q if d["has_mh"] and not d["weak"] and len(d["S"]) >= 2]
weak = [d for d in Q if d["has_mh"] and d["weak"] and len(d["S"]) >= 2]


def sel(region, cap, votes=4):
    e = [d for d in region if d["valid"] and d["votes"] == votes and d["fused"] > 0]
    e.sort(key=lambda d: (-d["fused"], d["qk"]))
    return e[:cap], e


a, ae = sel(nonweak, 15)
b_nw, be_nw = sel(nonweak, 30)
b_w, be_w = sel(weak, 30)
moved = {d["qk"] for d in a} | {d["qk"] for d in b_nw} | {d["qk"] for d in b_w}
print("wcap proxy fires: arm a", len(a), "/", len(ae), "| b nonweak", len(b_nw), "/", len(be_nw),
      "| b weak", len(b_w), "/", len(be_w))


def swap_state(d):
    e = dict(d)
    e["S"] = [d["S"][1], d["S"][0]] + d["S"][2:]
    e["keys"] = [d["keys"][1], d["keys"][0]] + d["keys"][2:]
    e["formula"] = [d["formula"][1], d["formula"][0]] + d["formula"][2:]
    e["metric"] = [d["metric"][1], d["metric"][0]] + d["metric"][2:]
    e["t"] = {1: 2, 2: 1}.get(d["t"], d["t"])
    return e


Q0 = Q
Q2 = [swap_state(d) if d["qk"] in moved else d for d in Q]
for d in Q2:
    d["t0"] = next(x["t"] for x in Q0 if x["qk"] == d["qk"])


def mrr(Qx):
    return float(np.mean([rr(d["t"]) for d in Qx]))


print("base MRR pre-swap", round(mrr(Q0), 4), "post-wcap proxy", round(mrr(Q2), 4),
      "| truth-in", sum(1 for d in Q2 if d["t"]), "| 2-5 bucket", sum(1 for d in Q2 if 2 <= d["t"] <= 5))


# ---------------------------------------------------------------- rules
def order_A(d, tau, delta, m=None):
    """swap 1<->2 when |window-z margin| <= tau and cov2 - cov1 >= delta. m='shuffle' -> shuffled cov."""
    c = cv(d) if m is None else m
    if len(d["S"]) < 2 or not finite(c[1]) or not finite(c[0]):
        return None
    if d["S"][1] in BAD:
        return None
    if d["z12"] <= tau and c[1] - c[0] >= delta:
        return [d["S"][1], d["S"][0]] + d["S"][2:]
    return None


def order_B(d, delta, m=None):
    """bubble within ranks 2-5 when the coverage gap is >= delta; rank 1 and 6-25 untouched."""
    c = cv(d) if m is None else m
    L = list(d["S"])
    n = min(5, len(L))
    if n < 3:
        return None
    moved_any = False
    for i in range(1, n - 1):
        best, bj = c[i], -1
        for j in range(i + 1, n):
            if finite(c[j]) and finite(c[i]) and c[j] - c[i] >= delta and c[j] > best:
                best, bj = c[j], j
        if bj > 0:
            L.insert(i, L.pop(bj))
            moved_any = True
    return L if moved_any else None


def evaluate(name, Qx, rule, grid, ctrl_kind, seed=7, draws=DRAWS):
    h = np.array([d["h"] for d in Qx])
    out = []
    for par in grid:
        orders = {d["qk"]: o for d in Qx if (o := rule(d, *par)) is not None}
        dl = np.array([delta_of(d, orders[d["qk"]]) if d["qk"] in orders else 0.0 for d in Qx])
        ups = sum(1 for d in Qx if d["qk"] in orders and d["t"] and
                  delta_of(d, orders[d["qk"]]) > 1e-12)
        dns = sum(1 for d in Qx if d["qk"] in orders and d["t"] and
                  delta_of(d, orders[d["qk"]]) < -1e-12)
        out.append(dict(par=par, fires=len(orders), units=float(dl.sum()),
                        fit=float(dl[h == 0].sum()), test=float(dl[h == 1].sum()),
                        up=int(ups), down=int(dns)))
    best = max(out, key=lambda r: (r["fit"], r["units"]))
    # controls for the fit-selected parameter
    rng = np.random.default_rng(seed)
    fired = [d for d in Qx if rule(d, *best["par"]) is not None]
    null = np.empty(draws)
    for k in range(draws):
        tot = 0.0
        for d in fired:
            c = cv(d)
            if ctrl_kind == "shuffle":
                m = c.copy()
                rng.shuffle(m)
                o = rule(d, *best["par"], m=m)
            elif ctrl_kind == "placeA":
                j = int(rng.integers(1, min(5, len(d["S"]))))
                o = [d["S"][j], d["S"][0]] + [s for i, s in enumerate(d["S"]) if i not in (0, j)]
            else:  # placeB: random permutation of ranks 2-5
                n = min(5, len(d["S"]))
                p = list(range(1, n))
                rng.shuffle(p)
                o = [d["S"][0]] + [d["S"][i] for i in p] + d["S"][n:]
            tot += delta_of(d, o) if o is not None else 0.0
        null[k] = tot
    res = dict(name=name, ctrl=ctrl_kind, best=best, grid=out,
               ctrl_mean=float(null.mean()), ctrl_p95=float(np.quantile(null, 0.95)),
               p_ge=float((np.sum(null >= best["units"] - 1e-12) + 1) / (draws + 1)),
               fires_fit=sum(1 for d in fired if d["h"] == 0), fires_test=sum(1 for d in fired if d["h"] == 1))
    return res


def jitter(Qx, sigmas=(0.02, 0.05, 0.1, 0.2, 0.4), draws=100, seed=99):
    """SKILL_RULE random score jitter on the base order; fit-selected sigma, test reported."""
    rng = np.random.default_rng(seed)
    h0 = [d for d in Qx if d["h"] == 0]
    h1 = [d for d in Qx if d["h"] == 1]
    out = {}
    for s in sigmas:
        f0 = np.empty(draws)
        f1 = np.empty(draws)
        for k in range(draws):
            t0 = t1 = 0.0
            for d in Qx:
                b = d["base"] + rng.normal(0, s, len(d["base"]))
                o = [d["S"][i] for i in np.argsort(-b, kind="stable")]
                v = delta_of(d, o)
                if d["h"] == 0:
                    t0 += v
                else:
                    t1 += v
            f0[k], f1[k] = t0, t1
        out[s] = dict(fit=float(f0.mean()), test=float(f1.mean()), units=float(f0.mean() + f1.mean()),
                      p95=float(np.quantile(f0 + f1, 0.95)))
    bs = max(out, key=lambda s: out[s]["fit"])
    return dict(by_sigma={str(k): v for k, v in out.items()}, fit_selected=bs, chosen=out[bs])


def main():
    rep = {}
    for tag, Qx in (("pre", Q0), ("postwcap", Q2)):
        print("\n==", tag, "MRR", round(mrr(Qx), 4))
        rep[tag] = {}
        # Arm A: rank-1 tie-break
        gridA = [(tau, delta) for tau in (0.05, 0.1, 0.2, 0.3, 0.5) for delta in (0.0, 0.01, 0.02, 0.05)]
        rep[tag]["A"] = evaluate("A tie-break", Qx, order_A, gridA, "shuffle")
        rep[tag]["A_place"] = evaluate("A tie-break", Qx, order_A, gridA, "placeA", seed=11)
        # Arm B: ranks 2-5 reorder
        gridB = [(d,) for d in (0.0, 0.005, 0.01, 0.02, 0.05, 0.1)]
        rep[tag]["B"] = evaluate("B reorder 2-5", Qx, order_B, gridB, "shuffle")
        rep[tag]["B_place"] = evaluate("B reorder 2-5", Qx, order_B, gridB, "placeB", seed=12)
        rep[tag]["jitter"] = jitter(Qx)
        for k in ("A", "A_place", "B", "B_place"):
            r = rep[tag][k]
            print(k, "best", r["best"], "ctrl_p95", round(r["ctrl_p95"], 3), "p", round(r["p_ge"], 3),
                  "fires fit/test", r["fires_fit"], r["fires_test"])
        print("jitter fit-sel", rep[tag]["jitter"]["fit_selected"], rep[tag]["jitter"]["chosen"])
    json.dump(rep, open(f"{W}/t13s_price.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
