"""T13_SUBF step 5: mechanism (same-formula window) + scorer-cfg sensitivity + the leader-blind veto."""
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
SP = __import__("pandas").read_parquet(W / "r5_spectra.parquet")
SP["key"] = SP.key.astype(str)
SPEC = {k: g.copy() for k, g in SP.groupby("key")}
import t13s_bench as BB  # noqa: E402


def formulas(d, lo, hi):
    return set(d["formula"][lo:hi])


def main():
    # ---- mechanism: how same-formula is the window?
    hom = {k: 0 for k in ("1-2", "1-5", "2-5")}
    for d in Q:
        f = d["formula"]
        hom["1-2"] += int(len({f[0], f[1]}) == 1)
        hom["1-5"] += int(len(set(f[:5])) == 1)
        hom["2-5"] += int(len(set(f[1:5])) == 1)
    print("lists whose window is a single formula:", hom, "of", len(Q))
    band = [d for d in Q if 2 <= d["t"] <= 5]
    print("band lists (truth 2-5): all same formula 1-5 on",
          sum(1 for d in band if len(set(d["formula"][:5])) == 1), "of", len(band))

    # ---- scorer-cfg sensitivity: does any variant separate the band?
    variants = {
        "default(0.6,linear,5mDa,-2..3,2br)": None,
        "baseline(sqrt,10mDa,-2..2)": dict(frag.BASELINE_CFG),
        "one_bond": dict(frag.DEFAULT_CFG, max_breaks=1),
        "w2_1.0": dict(frag.DEFAULT_CFG, w2=1.0),
        "tol2mDa": dict(frag.DEFAULT_CFG, tol=0.002),
        "no_hshift": dict(frag.DEFAULT_CFG, h_shifts=(0,)),
    }
    res = {}
    for name, cfg in variants.items():
        cov = {}
        cache = {}
        for d in Q:
            spec = BB.spectra_of(SPEC[d["qk"]])
            v = frag.score_molecule(spec, d["S"][:10], cfg=cfg, cache=cache)
            cov[d["qk"]] = np.array([np.nan if x is None else float(x) for x in v])
        g2, brk = [], 0
        for d in band:
            c = cov[d["qk"]]
            g2.append(c[d["t"] - 1] - c[1])
        for d in Q:
            if d["t"] != 1:
                continue
            c = cov[d["qk"]]
            if np.nanmax(c[1:5]) - c[0] > 0.0:
                brk += 1
        pres = [d for d in Q if 1 <= d["t"] <= 10]
        cc = np.array([cov[d["qk"]][d["t"] - 1] for d in pres])
        rr = np.array([d["t"] for d in pres], float)
        rho = float(np.corrcoef(np.argsort(np.argsort(cc)), np.argsort(np.argsort(rr)))[0, 1])
        # price arm B (raw) for this variant
        P.COV = {d["qk"]: dict(COV[d["qk"]], cov=list(cov[d["qk"]])) for d in Q}
        P.cv = lambda d, _c=cov: _c[d["qk"]]
        gridB = [(delta,) for delta in (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1)]
        rB = P.evaluate("B", P.Q2, P.order_B, gridB, "shuffle", draws=200)
        rA = P.evaluate("A", P.Q2, P.order_A, [(0.05, 0.0), (0.1, 0.0), (0.2, 0.0), (0.3, 0.0)], "shuffle", draws=200)
        res[name] = dict(band_gap_pos=int(sum(g > 1e-9 for g in g2)),
                         band_gap_zero=int(sum(abs(g) <= 1e-9 for g in g2)),
                         band_gap_neg=int(sum(g < -1e-9 for g in g2)),
                         band_gaps=[round(float(g), 4) for g in g2],
                         break_1=int(brk), rho_truth=round(rho, 3),
                         B_best=rB["best"], A_best=rA["best"])
        print(name, "| band gap +/0/- =", res[name]["band_gap_pos"], res[name]["band_gap_zero"], res[name]["band_gap_neg"],
              "| break rank1", brk, "| rho", round(rho, 3), "| B", rB["best"]["units"], "| A", rA["best"]["units"])

    # ---- leader-blind veto: demote a leader that explains almost nothing when a 2-5 candidate explains a lot
    cov = {d["qk"]: np.asarray(COV[d["qk"]]["cov"], float) for d in Q}

    def veto(d, lo, hi):
        c = cov[d["qk"]]
        if len(d["S"]) < 3 or not np.isfinite(c[0]):
            return None
        if c[0] <= lo:
            j = int(np.nanargmax(np.where(np.isfinite(c[1:5]), c[1:5], -9))) + 1
            if np.isfinite(c[j]) and c[j] >= hi:
                return [d["S"][j], d["S"][0]] + [s for i, s in enumerate(d["S"]) if i not in (0, j)]
        return None

    P.cv = lambda d: cov[d["qk"]]
    P.COV = {d["qk"]: dict(COV[d["qk"]], cov=list(cov[d["qk"]])) for d in Q}
    gridV = [(lo, hi) for lo in (0.05, 0.1, 0.2) for hi in (0.2, 0.3, 0.5)]
    rV = P.evaluate("veto", P.Q2, veto, gridV, "placeA", draws=500)
    print("\nveto best", rV["best"], "p95", round(rV["ctrl_p95"], 3), "p", round(rV["p_ge"], 3))
    res["veto"] = rV
    json.dump(res, open(W / "t13s_more.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
