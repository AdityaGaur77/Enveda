"""R6-AGG measured aggregator comparison on real per-spectrum score caches.

Per-spectrum scores come from analysis/deepseek/r6_e1/scores_*.pkl (sanpier-v1
spectrum->candidate scorer, exact score_neural.py math, real spectra + candidates).
This is the only real per-spectrum score instrument in the repo; the e160 forward
scorers (V10/V9/CP) share the same "score each spectrum, then combine" structure.

Outputs JSON under analysis/deepseek/r6_agg/.
"""
import pickle, json, hashlib, os
import numpy as np

R = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\r6_e1"
OUT = r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\r6_agg"
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(0)


def tie_rank(scores, truth_idx):
    s = np.asarray(scores, float); t = s[truth_idx]
    return 1.0 + np.sum(s > t) + 0.5 * (np.sum(s == t) - 1)


def mrr25(scores, truth_idx):
    r = tie_rank(scores, truth_idx)
    return (1.0 / r) if r <= 25 else 0.0


def agg_mean(S): return S.mean(axis=0)
def agg_median(S): return np.median(S, axis=0)
def agg_trim(S):
    if S.shape[0] >= 3:
        return np.sort(S, axis=0)[1:-1].mean(axis=0)
    return S.mean(axis=0)
def agg_max(S): return S.max(axis=0)
def agg_rankavg(S):
    n, k = S.shape; Rk = np.empty_like(S, float)
    for i in range(n):
        order = np.argsort(-S[i]); ranks = np.empty(k, float)
        ranks[order] = np.arange(1, k + 1)
        uniq, inv, cnt = np.unique(S[i], return_inverse=True, return_counts=True)
        for u in range(len(uniq)):
            if cnt[u] > 1:
                m = inv == u; ranks[m] = ranks[m].mean()
        Rk[i] = ranks
    return -Rk.mean(axis=0)


AGGS = {"mean": agg_mean, "median": agg_median, "trim": agg_trim,
        "max": agg_max, "rankavg": agg_rankavg}


def md5half(mid):
    return int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2


def summarize(recs, sel):
    rr = [r for r in recs if sel is None or r["half"] == sel]
    out = {"n": len(rr)}
    for name in AGGS:
        out[name] = {"mrr": float(np.mean([r["mrr"][name] for r in rr])),
                     "top1": float(np.mean([r["top1"][name] for r in rr]))}
    return out


def eval_bench(tag, draws=120):
    mols = pickle.load(open(os.path.join(R, f"scores_{tag}.pkl"), "rb"))
    recs = []
    dis = {"agree": 0, "disagree": 0, "nmol": 0, "pair": [], "tau": []}
    from scipy.stats import kendalltau
    for m in mols:
        S = np.asarray(m["scores"], float)
        cands = m["cands"]
        truth = [i for i, c in enumerate(cands) if c["truth"]]
        if not truth:
            continue
        ti = truth[0]
        ns = S.shape[0]
        if ns >= 2:
            dis["nmol"] += 1
            tops = [int(np.argmax(S[i])) for i in range(ns)]
            if len(set(tops)) == 1: dis["agree"] += 1
            else: dis["disagree"] += 1
            for i in range(min(ns, 4)):
                for j in range(i + 1, min(ns, 4)):
                    dis["pair"].append(int(tops[i] != tops[j]))
                    if S.shape[1] <= 60:
                        t = kendalltau(S[i], S[j]).statistic
                        if np.isfinite(t): dis["tau"].append(float(t))
        rec = {"mid": m["mid"], "half": md5half(m["mid"]), "ns": ns,
               "mrr": {}, "top1": {}, "_S": S, "_ti": ti,
               "_sd": float(np.std(S, axis=0).mean() + 1e-9)}
        for name, fn in AGGS.items():
            v = fn(S)
            rec["mrr"][name] = mrr25(v, ti)
            rec["top1"][name] = int(np.argmax(v) == ti)
        recs.append(rec)

    allsum = summarize(recs, None)
    test = [r for r in recs if r["half"] == 1]
    boot = {}
    for name in AGGS:
        if name == "mean": continue
        d = np.array([r["mrr"][name] - r["mrr"]["mean"] for r in test], float)
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
        boot[name] = {"dMRR_test": float(d.mean()),
                      "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                      "rank1_flips_all": int(sum(r["top1"][name] != r["top1"]["mean"] for r in recs))}

    def jitter_dmrr(sigma, which_half, ndraw):
        sel = [r for r in recs if r["half"] == which_half]
        vals = []
        for _ in range(ndraw):
            dm = []
            for r in sel:
                base = agg_mean(r["_S"])
                jit = rng.normal(0, sigma * r["_sd"], size=base.shape)
                dm.append(mrr25(base + jit, r["_ti"]) - mrr25(base, r["_ti"]))
            vals.append(float(np.mean(dm)))
        return float(np.mean(vals))
    sig_grid = [0.0, 0.005, 0.01, 0.02, 0.04, 0.08, 0.15]
    fit = [(s, jitter_dmrr(s, 0, 40)) for s in sig_grid]
    best_sig = max(fit, key=lambda x: x[1])[0]
    jit_control = {"fit_curve": [[float(s), float(v)] for s, v in fit],
                   "best_sigma": float(best_sig),
                   "test_dMRR": jitter_dmrr(best_sig, 1, draws)}

    out = {"tag": tag, "n_molecules": len(recs),
           "disagreement": {
               "n_multi_spec": dis["nmol"],
               "frac_all_spec_agree_top1": dis["agree"] / max(dis["nmol"], 1),
               "frac_any_disagree": dis["disagree"] / max(dis["nmol"], 1),
               "mean_pairwise_top1_disagree": float(np.mean(dis["pair"])) if dis["pair"] else None,
               "mean_kendall_tau": float(np.mean(dis["tau"])) if dis["tau"] else None,
           },
           "all": allsum, "test_half": summarize(recs, 1), "fit_half": summarize(recs, 0),
           "paired_vs_mean_test": boot, "jitter_control": jit_control}
    json.dump(out, open(os.path.join(OUT, f"agg_{tag}.json"), "w"), indent=1)
    for r in recs: r.pop("_S", None)
    print("TAG", tag, "n", len(recs))
    print("DIS", json.dumps(out["disagreement"]))
    print("ALL", json.dumps(out["all"]))
    print("PAIRED", json.dumps(boot))
    print("JIT", json.dumps(jit_control))
    return out


if __name__ == "__main__":
    import sys
    tags = sys.argv[1:] or ["bench_mix_bv", "bench_npc_bv"]
    for tag in tags:
        print("#" * 25, tag)
        eval_bench(tag)
