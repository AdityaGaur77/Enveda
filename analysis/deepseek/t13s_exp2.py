"""T13_SUBF step 4: why raw coverage fails here (capacity bias) and reprice with capacity normalisation.

n_frag = number of distinct fragment masses the candidate can produce (0/1/2-bond cuts, the same
enumeration frag_rescore scores). cov_cap = coverage / log1p(n_frag)  -- the big_isomer 'cap' prior.
No truth is read to build any of it.
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/formula_eval"))
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import frag_rescore as frag  # noqa: E402
import n1_leakfree as N  # noqa: E402
import t13s_price as P  # noqa: E402

W = ROOT / "analysis/deepseek/work"
B = pickle.load(open(W / "t13s_bench.pkl", "rb"))
Q, COV = B["Q"], B["cov"]
BAD = P.BAD


def nfrag(smi, cache):
    if smi in cache:
        return cache[smi]
    lv = frag.fragment_levels(smi) if smi else None
    if lv is None:
        cache[smi] = np.nan
        return np.nan
    k1, k2 = lv[1], lv[2]
    cache[smi] = float(len(k1) + len(k2))
    return cache[smi]


def main():
    cache = {}
    nfr = {d["qk"]: np.array([nfrag(s, cache) for s in COV[d["qk"]]["S"]], float) for d in Q}
    cov = {d["qk"]: np.asarray(COV[d["qk"]]["cov"], float) for d in Q}
    cap = {k: cov[k] / np.log1p(nfr[k]) for k in cov}

    # ---- diagnostic 1: capacity bias of raw coverage
    x = np.concatenate([nfr[d["qk"]] for d in Q])
    y = np.concatenate([cov[d["qk"]] for d in Q])
    ok = np.isfinite(x) & np.isfinite(y)
    rk = np.argsort(np.argsort(x[ok]))
    rky = np.argsort(np.argsort(y[ok]))
    print("cells", int(ok.sum()), "Spearman(cov, n_frag) =", round(float(np.corrcoef(rk, rky)[0, 1]), 3),
          "Pearson =", round(float(np.corrcoef(x[ok], y[ok])[0, 1]), 3))
    dec = np.quantile(x[ok], np.linspace(0, 1, 6))
    for i in range(5):
        m = ok & (x >= dec[i]) & (x <= dec[i + 1])
        print("  n_frag %4d-%4d  n=%4d  mean cov %.3f  mean cap %.4f" %
              (dec[i], dec[i + 1], int(m.sum()), float(np.mean(y[m])), float(np.mean((y / np.log1p(x))[m]))))

    # ---- diagnostic 2: the 4 promotion cases and the loss cases under raw coverage
    print("\nband lists (truth 2-5): truth vs incumbent rank2")
    for d in Q:
        if not (2 <= d["t"] <= 5):
            continue
        c, n = cov[d["qk"]], nfr[d["qk"]]
        cc = cap[d["qk"]]
        tt = d["t"] - 1
        print("  t=%d  cov[1..5]=%s  truth(cov %.3f | cap %.4f) rank2(cov %.3f | cap %.4f) gap %+0.3f | cap gap %+0.4f  sameFormula=%s" %
              (d["t"], np.round(c[:5], 3), c[tt], cc[tt], c[1], cc[1], c[tt] - c[1], cc[tt] - cc[1],
               d["formula"][tt] == d["formula"][0]))
    print("\nrank-1 lists where a 2-5 candidate out-covers the leader (would break):")
    nb = 0
    for d in Q:
        if d["t"] != 1:
            continue
        c, cc = cov[d["qk"]], cap[d["qk"]]
        j = int(np.nanargmax(c[1:5])) + 1
        if c[j] - c[0] > 0.0:
            nb += 1
            print("  cov %s  best 2-5 j=%d gap %+0.3f (cap gap %+0.4f) sameFormula %s n_frag %s" %
                  (np.round(c[:5], 3), j + 1, c[j] - c[0], cc[j] - cc[0],
                   d["formula"][j] == d["formula"][0], np.round(nfr[d["qk"]][:5], 0)))
    print("  total", nb, "of 31")

    # ---- capacity-normalised truth signal
    pres = [d for d in Q if 1 <= d["t"] <= 10]
    rr = np.array([d["t"] for d in pres], float)
    for nm, sig in (("cov", cov), ("cap", cap)):
        cc = np.array([sig[d["qk"]][d["t"] - 1] for d in pres])
        print("\nSpearman(%s_truth, truth_rank) = %+.3f" % (nm, float(np.corrcoef(np.argsort(np.argsort(cc)), np.argsort(np.argsort(rr)))[0, 1])))

    # ---- reprice arm A / B on cap
    P.CAP = cap
    P.NFR = nfr

    def cv_raw(d):
        return cov[d["qk"]]

    def cv_cap(d):
        return cap[d["qk"]]

    rep = {}
    for tag, Qx in (("pre", P.Q0), ("postwcap", P.Q2)):
        rep[tag] = {}
        gridA = [(tau, delta) for tau in (0.05, 0.1, 0.2, 0.3, 0.5) for delta in (0.0, 0.01, 0.02, 0.05)]
        gridB = [(d,) for d in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1)]
        for sig_name, fn in (("cap", cv_cap),):
            P.cv = fn
            P.COV = {d["qk"]: dict(COV[d["qk"]], cov=list(fn(d))) for d in Q}
            rep[tag]["A_" + sig_name] = P.evaluate("A cap", Qx, P.order_A, gridA, "shuffle")
            rep[tag]["B_" + sig_name] = P.evaluate("B cap", Qx, P.order_B, gridB, "shuffle")
        for k, r in rep[tag].items():
            print(tag, k, "best", r["best"], "p95", round(r["ctrl_p95"], 3), "p", round(r["p_ge"], 3))
    json.dump(rep, open(W / "t13s_price_cap.json", "w"), indent=1, default=float)
    np.save(W / "t13s_nfrag.npy", np.array([nfr[d["qk"]] for d in Q], dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
