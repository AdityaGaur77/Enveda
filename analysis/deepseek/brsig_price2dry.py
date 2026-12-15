import sys
sys.path.insert(0, r"C:/Users/adity/Downloads/Enveda/analysis/deepseek")
import brsig_price2 as P2

W = P2.W
orig_main = P2.main

# dry: GL only (ICE features not yet landed)
P2.FI_STUB = True

import pickle
import numpy as np


def main_dry():
    B = P2.Bench()
    FG = pickle.load(open(W + "brsig_feats_gl.pkl", "rb"))
    FI = {}
    for mode in ("six", "sangl"):
        C = P2.build_context(B, FI, FG, mode=mode)
        ncov = sum(c["covered"] for c in C)
        print(f"== mode {mode}: covered lists {ncov}, truth-in-25 under baseline:",
              sum(1 for c in C if c["trank6"] is not None))
        P2.gate_prices("REF_N44 (4/4 neural)", C, lambda c: c["votes"] == 4)
        P2.gate_prices("REF_N34 (>=3/4)", C, lambda c: (c["votes"] or 0) >= 3)
        P2.gate_prices("REF_N44_F (4/4 + fused>0)", C, lambda c: c["votes"] == 4 and (c["fused_margin"] or 0) > 0)

        def sim_margin(c, tag):
            z = P2.z25(np.array([x if x is not None else np.nan for x in (c["fi"] if tag == "ice" else c["fg"])]))
            if c["chal6"] is None:
                return None
            zc, zl = z[c["chal6"]], z[c["lead6"]]
            if not (np.isfinite(zc) and np.isfinite(zl)):
                return None
            return float(zc - zl)
        P2.gate_prices("S1b: gl-only sims agree", C, lambda c: all(
            (sim_margin(c, t) is not None and sim_margin(c, t) > 0) for t in ("ice", "gl") if c["has_" + t]))

        def cov_of(c, tag, kind="ci"):
            arr = c[kind] if tag == "ice" else (c["cg"] if kind == "ci" else c["cgc"])
            li, ch = c["lead6"], c["chal6"]
            vl = arr[li] if li is not None else None
            vc = arr[ch] if ch is not None else None
            if vl is None or vc is None or not np.isfinite(vl) or not np.isfinite(vc):
                return None
            return float(vc - vl)

        def cov_mean_margin(c, kind="cov"):
            vals = [cov_of(c, t, "ci" if kind == "cov" else "cic") for t in ("ice", "gl") if c["has_" + t]]
            vals = [v for v in vals if v is not None]
            return float(np.mean(vals)) if vals else None
        for t in (0.0, 0.02, 0.05):
            P2.gate_prices(f"S2: N44 AND cov>{t:g}", C, lambda c, t=t: c["votes"] == 4 and (cov_mean_margin(c, "cov") or -9) > t)
        P2.gate_prices("S2b: cov>0 only", C, lambda c: (cov_mean_margin(c, "cov") or -9) > 0)
        P2.gate_prices("S2c: covc>0 only", C, lambda c: (cov_mean_margin(c, "covc") or -9) > 0)


main_dry()
