"""T12_BLIND pricing on the 116 leak-free r5-clean (ICE-blind / arm-a) lists.

Question: is there a better primary order for ICE-blind lists than the established
r5 proxy (neural z-sum + 0.25*z(pop))?  Candidates: CP/V11-only, popularity-weighted,
nn-only, sanpier stand-in.  Every arm is priced against a random-score-jitter control
(>=100 draws, fit-selected on the md5 fit half, reported on the test half), exactly as
SKILL_RULE.txt requires.

Also prices the arm-a challenger ORDER (current min-over-4 vs CP/V11-only vs pop-
weighted) through the established n1_leakfree price() harness, so the swap-rule and
primary-order readings are both covered.

Writes only analysis/deepseek/work/t12_blind_price.json.  No push, no kaggle writes.
"""
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import n1_leakfree as n

MODELS = ("v10", "v9", "cp", "v11")
LAM = dict(v10=0.48, v9=0.22, cp=0.16, v11=0.14)
DRAWS = 2000
SEED = 1211


def half(qk):
    return int(hashlib.md5(str(qk).encode()).hexdigest(), 16) % 2


def z(v):
    v = np.asarray(v, float)
    m, s = np.nanmean(v), np.nanstd(v)
    return np.nan_to_num((v - m) / s) if s > 0 else np.zeros(len(v))


def load():
    clean_df = pd.read_parquet(W / "r5_clean150.parquet")
    clean = set(clean_df.key.astype(str))
    hold = set((ROOT / "research/r1213/ft/hold_keys.txt").read_text().split())
    assert clean <= hold
    truth = dict(zip(clean_df.key.astype(str), clean_df.truth_skey.astype(str)))
    rows = {str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_300.pkl")["rows"] if str(r["qk"]) in clean}
    rows.update({str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_1000.pkl")["rows"] if str(r["qk"]) in clean})
    assert set(rows) == clean, (len(rows), len(clean))
    pop_df = pd.read_parquet(W / "r5_pool_cands2_all.parquet", columns=["qk", "skey", "pop"])
    pop_df = pop_df[pop_df.qk.astype(str).isin(clean)]
    pop = {(str(a), str(b)): float(c) for a, b, c in zip(pop_df.qk, pop_df.skey, pop_df["pop"])}
    out = []
    for qk in sorted(rows):
        r = rows[qk]
        keys = [str(k) for k in r["keys"]]
        if len(keys) < 2:
            continue
        pv = np.array([pop.get((qk, k), np.nan) for k in keys], float)
        pv = np.where(np.isfinite(pv), pv, np.nanmin(pv) if np.isfinite(pv).any() else 0.0)
        Z = {m: z(r[m]) for m in MODELS}
        out.append(dict(qk=qk, h=half(qk), keys=keys, Z=Z, Zpop=z(pv),
                        nn=sum(LAM[m] * Z[m] for m in MODELS),
                        san=z(r["san"]) if "san" in r else np.zeros(len(keys)),
                        tkey=truth[qk], n=len(keys), has_san=("san" in r)))
    assert len(out) == 116, len(out)
    return out


# ---- candidate primary orders (all are score vectors over the full pool) ----
def base(d, order):
    Z, P = d["Z"], d["Zpop"]
    nn = d["nn"]
    if order == "nnpop":     return nn + 0.25 * P          # current established proxy
    if order == "nn":        return nn                     # no popularity term
    if order == "cpv11":     return Z["cp"] + Z["v11"]     # CP/V11-only
    if order == "cpv11pop":  return Z["cp"] + Z["v11"] + 0.25 * P
    if order == "pop":       return P                      # popularity-only
    if order == "nnpop050":  return nn + 0.50 * P          # popularity-weighted
    if order == "nnpop100":  return nn + 1.00 * P
    if order == "san":       return d["san"]              # independent stand-in
    raise ValueError(order)


def mrr_at25(d, sc):
    order = np.argsort(-sc, kind="stable")[:25]
    keys = [d["keys"][i] for i in order]
    if d["tkey"] in keys:
        return 1.0 / (keys.index(d["tkey"]) + 1)
    return 0.0


def per_half(D, scfun):
    a = np.array([mrr_at25(d, scfun(d)) for d in D], float)
    h = np.array([d["h"] for d in D])
    return dict(all=float(a.mean()), fit=float(a[h == 0].mean()), test=float(a[h == 1].mean()),
                n_fit=int((h == 0).sum()), n_test=int((h == 1).sum()))


def primary_orders(D, rng):
    """MRR of each order; dMRR vs current; jitter controls and fit-selection."""
    base_name = "nnpop"
    b = per_half(D, lambda d: base(d, base_name))
    orders = ["nnpop", "nn", "cpv11", "cpv11pop", "pop", "nnpop050", "nnpop100", "san"]
    arms = {}
    for o in orders:
        m = per_half(D, lambda d, o=o: base(d, o))
        arms[o] = dict(mrr=m, d_all=m["all"] - b["all"], d_fit=m["fit"] - b["fit"], d_test=m["test"] - b["test"])

    # ---- jitter control 1: additive Gaussian noise on the current base score ----
    # sd = 0.25 * within-list sd of the base score (a "small" perturbation of rank near-ties).
    jit = []
    for _ in range(DRAWS):
        ds = []
        for d in D:
            s0 = base(d, base_name)
            sd = np.std(s0)
            s1 = s0 + rng.normal(0.0, 0.25 * sd if sd > 0 else 0.0, size=len(s0))
            ds.append(mrr_at25(d, s1))
        ds = np.asarray(ds)
        h = np.array([d["h"] for d in D])
        jit.append((ds.mean() - b["all"], ds[h == 0].mean() - b["fit"], ds[h == 1].mean() - b["test"]))
    jit = np.asarray(jit)
    ctrl_add = dict(draws=DRAWS, mean_all=float(jit[:, 0].mean()), p95_all=float(np.quantile(jit[:, 0], .95)),
                    mean_fit=float(jit[:, 1].mean()), p95_fit=float(np.quantile(jit[:, 1], .95)),
                    mean_test=float(jit[:, 2].mean()), p95_test=float(np.quantile(jit[:, 2], .95)))

    # ---- jitter control 2: random Dirichlet re-weighting of the 4 neural models ----
    jitw = []
    for _ in range(DRAWS):
        ds = []
        for d in D:
            w = rng.dirichlet(np.ones(4))
            s = sum(w[i] * d["Z"][MODELS[i]] for i in range(4)) + 0.25 * d["Zpop"]
            ds.append(mrr_at25(d, s))
        ds = np.asarray(ds)
        h = np.array([d["h"] for d in D])
        jitw.append((ds.mean() - b["all"], ds[h == 0].mean() - b["fit"], ds[h == 1].mean() - b["test"]))
    jitw = np.asarray(jitw)
    ctrl_w = dict(draws=DRAWS, mean_all=float(jitw[:, 0].mean()), p95_all=float(np.quantile(jitw[:, 0], .95)),
                  mean_fit=float(jitw[:, 1].mean()), p95_fit=float(np.quantile(jitw[:, 1], .95)),
                  mean_test=float(jitw[:, 2].mean()), p95_test=float(np.quantile(jitw[:, 2], .95)))

    # ---- fit-selected popularity-weight family (lambda grid) with matched jitter ----
    lam_grid = [0.0, 0.25, 0.5, 1.0, 2.0]
    def lam_mrr(d, lam): return mrr_at25(d, d["nn"] + lam * d["Zpop"])
    def fit_pick(rows):
        h = np.array([d["h"] for d in rows])
        best = None
        for lam in lam_grid:
            a = np.array([lam_mrr(d, lam) for d in rows])
            t = float(a[h == 0].mean())
            if best is None or t > best[1] + 1e-12:
                best = (lam, t)
        return best[0]
    lam_star = fit_pick(D)
    h = np.array([d["h"] for d in D])
    aa = np.array([lam_mrr(d, lam_star) for d in D])
    popfit = dict(grid=lam_grid, lam_star=lam_star,
                  d_fit=float(aa[h == 0].mean() - b["fit"]), d_test=float(aa[h == 1].mean() - b["test"]),
                  d_all=float(aa.mean() - b["all"]))
    # jitter: additive-noise draws, fit-select lam each draw, evaluate test half
    jfit = []
    for _ in range(DRAWS):
       Ds = []
        for d in D:
            e = dict(d)
            s0 = d["nn"]  # perturb the neural part; pop term stayed fixed in the arm
            sd = np.std(s0)
            e["nn"] = s0 + rng.normal(0.0, 0.25 * sd if sd > 0 else 0.0, size=len(s0))
            Ds.append(e)
        lstar = fit_pick(Ds)
        av = np.array([lam_mrr(e, lstar) for e in Ds])
        jfit.append(float(av[h == 1].mean() - b["test"]))
    jfit = np.asarray(jfit)
    popfit["jitter_test_p95"] = float(np.quantile(jfit, .95))
    popfit["jitter_test_mean"] = float(jfit.mean())

    return dict(base=b, arms=arms, ctrl_additive=ctrl_add, ctrl_dirichlet=ctrl_w, pop_fit=popfit)


def challenger_orders(c41, rng):
    """Arm-a challenger ORDER through n1.price: current min-over-4 vs CP/V11-only vs pop."""
    Q, _ = n.load_lists(c41, "nnpop")
    n.prepare_votes(Q, c41)
    pop_df = pd.read_parquet(W / "r5_pool_cands2_all.parquet", columns=["qk", "skey", "pop"])
    clean = set(pd.read_parquet(W / "r5_clean150.parquet").key.astype(str))
    pop_df = pop_df[pop_df.qk.astype(str).isin(clean)]
    POP = {(str(a), str(b)): float(c) for a, b, c in zip(pop_df.qk, pop_df.skey, pop_df["pop"])}
    region = [d for d in Q if d["has_mh"] and not d["weak"] and len(d["S"]) >= 2]
    results = []
    for order in ("min4", "cpv11", "popw"):
        fires = {}
        for d in region:
            L = d["S"]
            lead = L[0]
            fl = d["formula"][0]
            # all-4 raw agreement gate (same as cell 41 arm a)
            cand = []
            for c in L[1:]:
                if c in ("", "C", "CC", "CCC") or not fl or d["formula"][L.index(c)] != fl:
                    continue
                if d["metric"][L.index(c)] == d["metric"][0]:
                    continue
                rc = [d["raw"][m].get(c, np.nan) for m in MODELS]
                rl = [d["raw"][m].get(lead, np.nan) for m in MODELS]
                if not (np.isfinite(rc).all() and np.isfinite(rl).all() and all(x > y for x, y in zip(rc, rl))):
                    continue
                Zm = {m: d["_c2_z"](L, d["raw"][m]) if False else None for m in MODELS}
                # z over the list via n1's z (list-level, finite only)
                zc = {m: z([d["raw"][m].get(s, np.nan) for s in L]) for m in MODELS}
                zl = {m: zc[m][L.index(lead)] for m in MODELS}
                zcc = {m: zc[m][L.index(c)] for m in MODELS}
                m4 = min(zcc[m] - zl[m] for m in MODELS)
                m2 = min(zcc["cp"] - zl["cp"], zcc["v11"] - zl["v11"])
                pc = POP.get((d["qk"], d["keys"][L.index(c)]), 0.0)
                pl = POP.get((d["qk"], d["keys"][0]), 0.0)
                # comparable-scale popularity gap: within-list z of pop at leader/chal
                zp = z([POP.get((d["qk"], k), np.nan) for k in d["keys"]])
                mpop = m4 + 0.25 * (zp[L.index(c)] - zp[0])
                score = {"min4": m4, "cpv11": m2, "popw": mpop}[order]
                cand.append((score, L.index(c) + 1))
            if cand:
                cand.sort(key=lambda t: (-t[0], t[1]))
                fires[d["qk"]] = cand[0][1]
        r = n.price("challenger order " + order, Q, fires, region, rng, "nnpop base; arm-a nonweak [M+H]+")
        results.append(r)
    return results


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    D = load()
    primary = primary_orders(D, rng)
    c41 = n.load_c41()
    chal = challenger_orders(c41, rng)
    out = dict(primary=primary, challenger=chal,
               meta=dict(lists=len(D), draws=DRAWS, seed=SEED,
                         fit=sum(d["h"] == 0 for d in D), test=sum(d["h"] == 1 for d in D),
                         seconds=round(time.time() - t0, 1)))
    (W / "t12_blind_price.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf8")

    print("=== PRIMARY ORDERS (MRR@25, 116 r5-clean) ===")
    b = primary["base"]
    print("base nnpop: all %.5f fit %.5f test %.5f" % (b["all"], b["fit"], b["test"]))
    for o, a in primary["arms"].items():
        print("%-10s d_all %+.5f d_fit %+.5f d_test %+.5f  (MRR %.5f)" %
              (o, a["d_all"], a["d_fit"], a["d_test"], a["mrr"]["all"]))
    print("jitter additive :", {k: round(v, 5) for k, v in primary["ctrl_additive"].items() if k != "draws"})
    print("jitter dirichlet:", {k: round(v, 5) for k, v in primary["ctrl_dirichlet"].items() if k != "draws"})
    print("pop fit-selected:", {k: (round(v, 5) if isinstance(v, float) else v) for k, v in primary["pop_fit"].items()})
    print("=== ARM-A CHALLENGER ORDER (n1 price) ===")
    for r in chal:
        print(r["name"], "fires", r["fires"], "fix/hurt", r["fix"], r["hurt"],
              "units", r["units"], "halves", r["half0"], r["half1"], "jitter p95", r["jitter_p95"])
    print("wrote", W / "t12_blind_price.json", "seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
