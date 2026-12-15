"""Aggregator comparison + lambda-blend + random-jitter control.

Usage: python analysis/deepseek/ag_eval.py <scores.pkl> <tag> [--key key|mid] [--mincand N] [--minns N]

Aggregators: mean, median, trim, rankavg, max, geom  (global, deployed semantics)
             gmean, gmax  (per spectrum-group then equal-weight groups = the proposed patch)

Grouping reproduces the deployed V10/V9 key from the condition tuple:
  ('positive','[M+H]+',(20.0,40.0,60.0))  -> round(mean(CE)/5)*5
  ('positive','[M+H]+','LC-ESI-Orbitrap') -> instrument label (external bench)

Output: analysis/deepseek/r6_agg/agg_<tag>.json
"""
import json, os, sys, hashlib, pickle
import numpy as np
from scipy.stats import kendalltau

OUT = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\r6_agg"
rng = np.random.default_rng(0)


def half_of(x):
    return int(hashlib.md5(str(x).encode()).hexdigest(), 16) % 2


def tie_rank(s, ti):
    t = s[ti]
    return 1.0 + float(np.sum(s > t)) + 0.5 * float(np.sum(s == t) - 1)


def mrr25(s, ti):
    r = tie_rank(s, ti)
    return 1.0 / r if r <= 25 else 0.0


def top1(s):
    return int(np.argmax(s))


def zscore(v):
    sd = float(np.std(v))
    return (v - float(np.mean(v))) / (sd if sd > 1e-12 else 1.0)


def a_mean(S):
    return S.mean(0)


def a_median(S):
    return np.median(S, 0)


def a_trim(S):
    n = S.shape[0]
    if n >= 4:
        return np.sort(S, 0)[1:-1].mean(0)
    if n == 3:
        return (np.sort(S, 0)[1:2].mean(0) + np.sort(S, 0)[1:-1].mean(0)) * 0.5
    return S.mean(0)


def a_max(S):
    return S.max(0)


def a_rankavg(S):
    n, k = S.shape
    R = np.empty((n, k))
    for i in range(n):
        r = np.empty(k)
        r[np.argsort(-S[i])] = np.arange(1, k + 1)
        u, inv, cnt = np.unique(S[i], return_inverse=True, return_counts=True)
        for j in range(len(u)):
            if cnt[j] > 1:
                m = inv == j
                r[m] = r[m].mean()
        R[i] = r
    return -R.mean(0)


def a_geom(S):
    lo = S.min()
    return np.exp(np.log(np.maximum(S - lo + 1e-6, 1e-12)).mean(0)) + lo


def group_ids(conds, n):
    """Deployed V10/V9 group key, derived from the recorded condition tuples."""
    keys = []
    for i in range(n):
        c = conds[i] if conds is not None and i < len(conds) else None
        if c is None:
            keys.append((None,)); continue
        mode = str(c[0]); ad = str(c[1])
        ce = c[2] if len(c) > 2 else None
        if isinstance(ce, (tuple, list, np.ndarray)):
            a = np.asarray(ce, float)
            cev = float(a.mean()) if a.size else 0.0
            gk = ("ce", round(cev / 5.0) * 5.0)
        elif isinstance(ce, str):
            gk = ("instr", ce)
        else:
            gk = ("raw", float(ce) if ce is not None else 0.0)
        keys.append((mode, ad, gk))
    _, inv = np.unique(np.array([str(k) for k in keys]), return_inverse=True)
    return inv


def a_gmean(S, g):
    out = np.zeros(S.shape[1])
    for gi in np.unique(g):
        out += S[g == gi].mean(0)
    return out / len(np.unique(g))


def a_gmax(S, g):
    out = np.zeros(S.shape[1])
    for gi in np.unique(g):
        out += S[g == gi].max(0)
    return out / len(np.unique(g))


AGGS = {"mean": a_mean, "median": a_median, "trim": a_trim, "rankavg": a_rankavg,
        "max": a_max, "geom": a_geom, "gmean": a_gmean, "gmax": a_gmax}
ROBUST = ["median", "trim", "gmean", "gmax", "rankavg", "max"]
LAM = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]


def apply_agg(name, r):
    if name in ("gmean", "gmax"):
        return AGGS[name](r["S"], r["g"])
    return AGGS[name](r["S"])


def load(path, keyfield):
    recs = pickle.load(open(path, "rb"))
    out = []
    for m in recs:
        S = np.asarray(m.get("S", m.get("scores")), float)
        cands = m["cands"]
        truth = [i for i, c in enumerate(cands) if c.get("truth")]
        if not truth or S.shape[1] != len(cands) or S.shape[0] < 1:
            continue
        ident = m.get(keyfield, m.get("mid"))
        out.append({"id": ident, "h": half_of(ident), "conds": m.get("conds"),
                    "S": S, "ti": truth[0], "g": group_ids(m.get("conds"), S.shape[0])})
    return out


def metrics(recs, vecs):
    return {"mrr": float(np.mean([mrr25(v, r["ti"]) for v, r in zip(vecs, recs)])),
            "top1": float(np.mean([top1(v) == r["ti"] for v, r in zip(vecs, recs)]))}


def blend_vecs(recs, rob, lam):
    out = []
    for r in recs:
        out.append((1 - lam) * zscore(apply_agg("mean", r)) + lam * zscore(apply_agg(rob, r)))
    return out


def jitter_vecs(recs, lam, ndraw, seed):
    rr = np.random.default_rng(seed)
    base = [zscore(apply_agg("mean", r)) for r in recs]
    return [[b + lam * rr.normal(0, 1, b.shape) for b in base] for _ in range(ndraw)]


def main():
    path, tag = sys.argv[1], sys.argv[2]
    keyfield = "key"
    if "--key" in sys.argv:
        keyfield = sys.argv[sys.argv.index("--key") + 1]
    recs = load(path, keyfield)
    if "--mincand" in sys.argv:
        mc = int(sys.argv[sys.argv.index("--mincand") + 1])
        recs = [r for r in recs if r["S"].shape[1] >= mc]
    if "--minns" in sys.argv:
        mn = int(sys.argv[sys.argv.index("--minns") + 1])
        recs = [r for r in recs if r["S"].shape[0] >= mn]
    fit = [r for r in recs if r["h"] == 0]
    test = [r for r in recs if r["h"] == 1]
    res = {"tag": tag, "n": len(recs), "n_fit": len(fit), "n_test": len(test),
           "mean_n_spec": float(np.mean([r["S"].shape[0] for r in recs])),
           "mean_k": float(np.mean([r["S"].shape[1] for r in recs]))}

    # group structure
    nsg, multi = [], 0
    for r in recs:
        u = np.unique(r["g"])
        nsg.append(len(u))
        multi += int(any((r["g"] == gi).sum() > 1 for gi in u))
    res["groups"] = {"mean_groups_per_mol": float(np.mean(nsg)),
                     "frac_mols_with_multi_spectrum_group": multi / max(len(recs), 1),
                     "mean_spectra_per_group": float(np.mean([r["S"].shape[0] / len(np.unique(r["g"])) for r in recs]))}

    # ---- disagreement ----
    dis = {"agree": 0, "dis": 0, "pair": [], "tau": [], "n_multi": 0, "ndist": []}
    for r in recs:
        S = r["S"]; n = S.shape[0]
        if n < 2:
            continue
        tops = [top1(S[i]) for i in range(n)]
        dis["n_multi"] += 1
        dis["ndist"].append(len(set(tops)))
        if len(set(tops)) == 1:
            dis["agree"] += 1
        else:
            dis["dis"] += 1
        for i in range(n):
            for j in range(i + 1, n):
                dis["pair"].append(int(tops[i] != tops[j]))
                if S.shape[1] <= 60:
                    t = kendalltau(S[i], S[j]).statistic
                    if np.isfinite(t):
                        dis["tau"].append(float(t))
    res["disagreement"] = {
        "n_multi_spec_mols": dis["n_multi"],
        "frac_all_spectra_same_top1": dis["agree"] / max(dis["n_multi"], 1),
        "frac_mols_ge2_distinct_top1": float(np.mean([x >= 2 for x in dis["ndist"]])) if dis["ndist"] else None,
        "mean_pairwise_top1_disagree": float(np.mean(dis["pair"])) if dis["pair"] else None,
        "mean_kendall_tau": float(np.mean(dis["tau"])) if dis["tau"] else None,
        "per_spectrum_mrr_mean": float(np.mean([np.mean([mrr25(r["S"][i], r["ti"]) for i in range(r["S"].shape[0])]) for r in recs])),
        "oracle_best_spectrum_mrr": float(np.mean([max(mrr25(r["S"][i], r["ti"]) for i in range(r["S"].shape[0])) for r in recs])),
    }

    fixed = {name: metrics(recs, [apply_agg(name, r) for r in recs]) for name in AGGS}

    blend = {}
    mean_fit = blend_vecs(fit, "median", 0.0)
    mean_fit_m = metrics(fit, mean_fit)["mrr"]
    for rob in ROBUST:
        fm = [(l, metrics(fit, blend_vecs(fit, rob, l))["mrr"]) for l in LAM]
        best = max(fm, key=lambda x: x[1])
        tv = blend_vecs(test, rob, best[0])
        mt = metrics(test, blend_vecs(test, "median", 0.0))
        d = np.array([mrr25(v, r["ti"]) - mrr25(b, r["ti"]) for v, b, r in zip(tv, blend_vecs(test, "median", 0.0), test)])
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]) if len(d) else np.zeros(2000)
        blend[rob] = {"lam": float(best[0]), "fit_mrr": float(best[1]),
                      "test_mrr": metrics(test, tv)["mrr"], "test_mean_mrr": mt["mrr"],
                      "test_delta": metrics(test, tv)["mrr"] - mt["mrr"],
                      "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      "all_mrr": metrics(recs, blend_vecs(recs, rob, best[0]))["mrr"],
                      "all_top1": metrics(recs, blend_vecs(recs, rob, best[0]))["top1"],
                      "rank1_flips_vs_mean": int(sum(top1(a) != top1(b) for a, b in zip(
                          blend_vecs(recs, rob, best[0]), [apply_agg("mean", r) for r in recs])))}

    jit = {}
    for lam in LAM:
        if lam == 0.0:
            continue
        fm = float(np.mean([metrics(fit, d)["mrr"] for d in jitter_vecs(fit, lam, 100, 11)]))
        tm = float(np.mean([metrics(test, d)["mrr"] for d in jitter_vecs(test, lam, 200, 22)]))
        jit[lam] = {"fit_mrr": fm, "test_mrr": tm}
    bj = max(jit.items(), key=lambda kv: kv[1]["fit_mrr"])
    res["jitter_control"] = {"grid": {str(k): v for k, v in jit.items()}, "lam": float(bj[0]),
                             "fit_mrr": bj[1]["fit_mrr"], "test_mrr": bj[1]["test_mrr"],
                             "test_mean_mrr": metrics(test, blend_vecs(test, "median", 0.0))["mrr"],
                             "test_delta": bj[1]["test_mrr"] - metrics(test, blend_vecs(test, "median", 0.0))["mrr"]}

    res["fixed"] = fixed
    res["blend"] = blend
    json.dump(res, open(os.path.join(OUT, "agg_%s.json" % tag), "w"), indent=1)
    print(json.dumps({k: res[k] for k in ["tag", "n", "n_fit", "n_test", "mean_n_spec", "mean_k", "groups", "disagreement"]}, indent=1))
    print("FIXED", json.dumps(fixed, indent=1))
    for rob in ROBUST:
        b = blend[rob]
        print("BLEND %-7s lam %.1f fit %.4f test %.4f (mean %.4f d %+.4f ci %s) flips %d"
              % (rob, b["lam"], b["fit_mrr"], b["test_mrr"], b["test_mean_mrr"], b["test_delta"], b["ci"], b["rank1_flips_vs_mean"]))
    print("JIT", json.dumps(res["jitter_control"], indent=1))


main()
