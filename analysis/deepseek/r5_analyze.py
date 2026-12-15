"""Rank analysis for R5-deep: truth ranks in same-formula pools, controls, CIs, board pricing.

Usage:
  python analysis/deepseek/r5_analyze.py --pkl r5_scores_300.pkl --depth 300
  python analysis/deepseek/r5_analyze.py --pkl r5_scores_1000.pkl --depth 1000
"""
import argparse, hashlib, json, pickle
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
WORK = R / "analysis/deepseek/work"
W = dict(v10=0.48, v9=0.22, cp=0.16, v11=0.14)
MODELS = ["v10", "v9", "cp", "v11"]


def zscore(v):
    v = np.asarray(v, float)
    ok = np.isfinite(v)
    if ok.sum() < 2:
        return np.zeros_like(v)
    mu, sd = v[ok].mean(), v[ok].std()
    return np.where(ok, (v - mu) / (sd if sd > 0 else 1.0), 0.0)


def fused_scores(sc, n):
    f = np.zeros(n)
    for m in MODELS:
        f += W[m] * zscore(np.asarray(sc[m][:n], float))
    return f


def rank_of(f, truth, keys, n):
    if truth not in keys[:n]:
        return None
    order = np.argsort(-f, kind="stable")
    pos = int(np.where(np.asarray(keys[:n])[order] == truth)[0][0])
    return pos + 1


def metrics(ranks, D):
    r = np.array([x if x is not None else np.nan for x in ranks], float)
    pres = np.isfinite(r)
    out = dict(n=len(r), n_present=int(pres.sum()), presence=float(pres.mean()))
    if pres.sum() == 0:
        out.update(top1=np.nan, top5=np.nan, top25=np.nan, top60=np.nan, median=np.nan,
                   mrr25=np.nan, mrr25_present=np.nan, mrr60=np.nan)
        return out
    rp = r[pres]
    for k in (1, 5, 25, 60):
        out["top%d" % k] = float((rp <= k).mean())
    out["median"] = float(np.median(rp))
    out["mrr25_present"] = float(np.mean(np.where(rp <= 25, 1.0 / rp, 0.0)))
    out["top25_all"] = float(np.mean(np.where(pres, r <= 25, False)))
    out["top5_all"] = float(np.mean(np.where(pres, r <= 5, False)))
    out["mrr60"] = float(np.mean(np.where(rp <= 60, 1.0 / rp, 0.0)))
    out["mrr25"] = float(np.mean(np.where(pres, np.where(r <= 25, 1.0 / np.maximum(r, 1), 0.0), 0.0)))
    return out


def boot_ci(ranks, D, n_boot=2000, seed=0):
    r = np.array([x if x is not None else np.nan for x in ranks], float)
    pres = np.isfinite(r)
    n = len(r)
    rng = np.random.default_rng(seed)
    t25, mrr = [], []
    idx_all = np.arange(n)
    for _ in range(n_boot):
        ix = rng.choice(idx_all, n, replace=True)
        p = pres[ix]; rr = r[ix][p]
        t25.append(float((rr <= 25).mean()) if p.sum() else np.nan)
        v = np.where(np.isfinite(r[ix]), np.where(np.nan_to_num(r[ix]) <= 25, 1.0 / np.maximum(r[ix], 1), 0.0), 0.0)
        mrr.append(float(v.mean()))
    ci = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
    return dict(top25_ci=ci(t25), mrr25_ci=ci(mrr))


def paired_boot(ra, rb, n_boot=2000, seed=3):
    """Paired bootstrap of arm A - arm B on top-25 rate (conditional) and MRR@25 (all queries)."""
    ra = np.array([x if x is not None else np.nan for x in ra], float)
    rb = np.array([x if x is not None else np.nan for x in rb], float)
    pres = np.isfinite(ra) & np.isfinite(rb)
    n = len(ra)
    rng = np.random.default_rng(seed)
    d25, dmrr = [], []
    for _ in range(n_boot):
        ix = rng.choice(n, n, replace=True)
        p = pres[ix]
        rr_a = ra[ix][p]; rr_b = rb[ix][p]
        d25.append(float((rr_a <= 25).mean() - (rr_b <= 25).mean()) if p.sum() else np.nan)
        va = np.where(p & (np.nan_to_num(ra[ix]) <= 25), 1.0 / np.maximum(ra[ix], 1), 0.0)
        vb = np.where(p & (np.nan_to_num(rb[ix]) <= 25), 1.0 / np.maximum(rb[ix], 1), 0.0)
        dmrr.append(float(va.mean() - vb.mean()))
    ci = lambda a: [float(np.nanpercentile(a, 2.5)), float(np.nanpercentile(a, 97.5))]
    return dict(d_top25=float(np.nanmean(d25)), d_top25_ci=ci(d25),
                d_mrr25=float(np.mean(dmrr)), d_mrr25_ci=ci(dmrr))


def arm_jitter(rows, truth, dep, minn, grid=(0.1, 0.2, 0.5, 1.0, 2.0, 4.0), reps=100, seed=12,
               arms=("v10", "v9", "cp", "v11", "fused", "san")):
    """Per-arm random-jitter control: same lambda grid, >=100 draws, lambda fit-selected on an md5
    half. An arm only counts as signal if its own test-half MRR@25 beats its jittered self."""
    rng = np.random.default_rng(seed)
    data, miss = [], 0
    for i, r in enumerate(rows):
        qk = str(r["qk"]); keys = [str(k) for k in r["keys"]]; n = min(dep, len(keys))
        if qk not in truth or n < max(2, minn):
            continue
        t = truth[qk]
        if t not in keys[:n]:
            data.append(dict(qk=qk, n=n, hit=False))
            miss += 1
            continue
        pos = keys[:n].index(t)
        zz = {m: zscore(np.asarray(r[m][:n], float)) for m in MODELS + ["san"]}
        zz["fused"] = fused_scores(r, n)
        data.append(dict(qk=qk, n=n, hit=True, pos=pos, z={m: zz[m] for m in arms}))
    halves = {"fit": [], "test": []}
    for d in data:
        h = int(hashlib.md5(d["qk"].encode()).hexdigest(), 16) % 2
        halves["fit" if h == 0 else "test"].append(d)

    def mrr25(part, arm, lam):
        vals = []
        for d in part:
            if not d["hit"]:
                vals.append(0.0); continue
            f = d["z"][arm] if lam == 0 else d["z"][arm] + rng.normal(0.0, lam, d["n"])
            order = np.argsort(-f, kind="stable")
            rank = int(np.where(order == d["pos"])[0][0]) + 1
            vals.append(1.0 / rank if rank <= 25 else 0.0)
        return float(np.mean(vals)) if vals else float("nan")

    out = {}
    for arm in arms:
        fit = {lam: np.mean([mrr25(halves["fit"], arm, lam) for _ in range(reps)]) for lam in grid}
        best = max(grid, key=lambda l: fit[l])
        test = [mrr25(halves["test"], arm, best) for _ in range(reps)]
        clean = mrr25(halves["test"], arm, 0.0)
        out[arm] = dict(lam=float(best), fit=float(fit[best]), jitter_test=float(np.mean(test)),
                        jitter_p90=float(np.percentile(test, 90)), clean_test=float(clean),
                        delta=float(clean - np.mean(test)), n_fit=len(halves["fit"]),
                        n_test=len(halves["test"]))
        print("  jitter %-5s lam %.2f clean(test) %.4f jitter(test) %.4f [p90 %.4f] delta %+.4f" % (
            arm, best, clean, np.mean(test), np.percentile(test, 90), clean - np.mean(test)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", default="r5_scores_300.pkl")
    ap.add_argument("--pkls", default="")
    ap.add_argument("--qfiles", default="r5_queries2.parquet")
    ap.add_argument("--exclude", default="r5_leak_scored.txt")
    ap.add_argument("--minn", type=int, default=2)
    ap.add_argument("--tag", default="")
    ap.add_argument("--depth", type=int, default=300)
    a = ap.parse_args()
    files = a.pkls.split(",") if a.pkls else [a.pkl]
    S = [pd.read_pickle(WORK / f) for f in files]
    rows = [r for s in S for r in s["rows"]]
    if a.exclude and (WORK / a.exclude).is_file():
        exc = set((WORK / a.exclude).read_text().split())
        rows = [r for r in rows if str(r["qk"]) not in exc]
        print("excluded %d leaked queries" % len(exc))
    q = pd.concat([pd.read_parquet(WORK / f) for f in a.qfiles.split(",")], ignore_index=True)
    truth = {str(r.key): str(r.truth_skey) for r in q.itertuples(index=False)}
    dep = a.depth

    arms = dict(v10=[], v9=[], cp=[], v11=[], san=[], fused=[])
    per_q = []
    for r in rows:
        qk = str(r["qk"]); keys = [str(k) for k in r["keys"]]; n = min(dep, len(keys))
        if qk not in truth or n < max(2, a.minn):
            continue
        t = truth[qk]
        f = fused_scores(r, n)
        rec = dict(qk=qk, n=n, truth_in=t in keys[:n])
        for m in MODELS + ["san"]:
            arms[m].append(rank_of(np.asarray(r[m][:n], float), t, keys, n))
        arms["fused"].append(rank_of(f, t, keys, n))
        rec["rank_fused"] = arms["fused"][-1]
        rec["rank_v10"] = arms["v10"][-1]
        rec["rank_san"] = arms["san"][-1]
        rec["presence_random"] = 1.0 if rec["truth_in"] else 0.0
        per_q.append(rec)

    print("== depth %d : %d queries, truth in pool %d (%.3f)" % (
        dep, len(per_q), sum(x["truth_in"] for x in per_q), np.mean([x["truth_in"] for x in per_q])))
    res = {}
    for name, rk in arms.items():
        m = metrics(rk, dep)
        if name in ("fused", "v10", "san"):
            m.update(boot_ci(rk, dep))
        res[name] = m
        print("%-6s top1 %.3f top5 %.3f top25 %.3f top25a %.3f top60 %.3f median %s mrr25c %.4f mrr25a %.4f" % (
            name, m["top1"], m["top5"], m["top25"], m["top25_all"], m["top60"],
            ("%.0f" % m["median"]) if np.isfinite(m["median"]) else "-", m["mrr25_present"], m["mrr25"]))

    # ---- random-jitter control: z(1/(i+1) pool-order prior) + N(0, lam), lam fit on an md5
    # fit half over a grid, 100 draws per lambda, evaluated on the held-out half.
    grid = [0.1, 0.25, 0.5, 1.0, 2.0, 4.0]
    idx = [i for i, r in enumerate(rows) if str(r["qk"]) in truth and min(dep, len(r["keys"])) >= max(2, a.minn)]
    halves = {"fit": [], "test": []}
    for i in idx:
        h = int(hashlib.md5(str(rows[i]["qk"]).encode()).hexdigest(), 16) % 2
        halves["fit" if h == 0 else "test"].append(i)
    rng = np.random.default_rng(11)
    base = {}
    for i in idx:
        n = min(dep, len(rows[i]["keys"]))
        base[i] = zscore(1.0 / np.arange(1, n + 1))
    fit_scores, test_scores = {}, {}
    for lam in grid:
        for rep in range(100):
            for part in ("fit", "test"):
                store = fit_scores if part == "fit" else test_scores
                mm = []
                for i in halves[part]:
                    r = rows[i]; qk = str(r["qk"]); keys = [str(k) for k in r["keys"]]
                    n = min(dep, len(keys))
                    if truth[qk] not in keys[:n]:
                        mm.append(np.nan); continue
                    f = base[i] + rng.normal(0.0, lam, n)
                    order = np.argsort(-f, kind="stable")
                    pos = int(np.where(np.asarray(keys[:n])[order] == truth[qk])[0][0]) + 1
                    mm.append(pos)
                arr = np.array(mm, float)
                store.setdefault(lam, []).append(
                    float(np.mean(np.where(np.isfinite(arr) & (np.nan_to_num(arr) <= 25), 1.0 / np.maximum(arr, 1), 0.0))))
    best = max(grid, key=lambda l: np.mean(fit_scores[l]))
    print("jitter control: best lambda %.2f  fit MRR25 %.4f  test MRR25 %.4f (100 draws)" % (
        best, np.mean(fit_scores[best]), np.mean(test_scores[best])))
    res["jitter"] = dict(lam=best, fit=float(np.mean(fit_scores[best])),
                         test=float(np.mean(test_scores[best])), n_fit=len(halves["fit"]),
                         n_test=len(halves["test"]))

    # ---- permutation control: shuffle the fused scores across candidates within each query
    perm_t25, perm_mrr = [], []
    for _ in range(200):
        t25, mrr = [], []
        for r in rows:
            qk = str(r["qk"]); keys = [str(k) for k in r["keys"]]; n = min(dep, len(keys))
            if qk not in truth or n < max(2, a.minn):
                continue
            if truth[qk] not in keys[:n]:
                t25.append(0.0); mrr.append(0.0); continue
            f = fused_scores(r, n)
            rng.shuffle(f)
            order = np.argsort(-f, kind="stable")
            pos = int(np.where(np.asarray(keys[:n])[order] == truth[qk])[0][0]) + 1
            t25.append(pos <= 25); mrr.append(1.0 / pos if pos <= 25 else 0.0)
        perm_t25.append(float(np.mean(t25))); perm_mrr.append(float(np.mean(mrr)))
    print("permutation control: top25 %.3f (mean over 200)  MRR25 %.4f" % (
        np.mean(perm_t25), np.mean(perm_mrr)))
    res["permutation"] = dict(top25=float(np.mean(perm_t25)), mrr25=float(np.mean(perm_mrr)))
    print("per-arm jitter control (MRR@25 on the held-out half):")
    res["jitter_arm"] = arm_jitter(rows, truth, dep, a.minn)
    res["random_analytic"] = dict(top25=float(min(25, dep) / dep),
                                  mrr25=float(np.sum(1.0 / np.arange(1, min(25, dep) + 1)) / dep))
    if "san" in arms:
        res["paired_fused_minus_san"] = paired_boot(arms["fused"], arms["san"])
        print("paired fused-san:", res["paired_fused_minus_san"])

    out = dict(depth=dep, arms=res, per_q=per_q, meta=[s.get("meta", {}) for s in S])
    # ---- CPU cost, restricted to the queries analysed here
    keep = {x["qk"] for x in per_q}
    tim = {}
    for s in S:
        for qk, t in (s.get("meta", {}) or {}).get("timings", {}).items():
            if str(qk) in keep:
                tim[str(qk)] = t
    if tim:
        T = pd.DataFrame(tim.values())
        T["cand"] = T.n.clip(lower=1)
        cost = {}
        for c in ("tprep", "t_v10", "t_v9", "t_cp", "t_v11", "t_san", "total"):
            cost[c] = float((T[c] / T.cand * 1000).median())
        cost["n_cand"] = int(T.cand.sum())
        cost["n_q"] = int(len(T))
        out["cost_s_per_1000"] = cost
        print("cost per 1000 candidates (median):", {k: round(v, 1) for k, v in cost.items() if k.startswith("t_")})
    fn = WORK / ("r5_analysis_%d%s.json" % (dep, a.tag))
    json.dump(out, open(fn, "w"), indent=1, default=float)
    print("saved", fn)


if __name__ == "__main__":
    main()
