"""BR_SIG final pricing: ICE + GLACIER features, both swap contexts, per-set breakdowns."""
import sys
sys.path.insert(0, r"C:/Users/adity/Downloads/Enveda/analysis/deepseek")
import json
import pickle
import numpy as np
import brsig_price2 as P2

W = P2.W
B = P2.Bench()
FI = pickle.load(open(W + "brsig_feats_ice.pkl", "rb"))
FG = pickle.load(open(W + "brsig_feats_gl.pkl", "rb"))
POL = P2.polarity_map()
OUT = {"meta": dict(n_rows=len(B.rows), n_truth=sum(r["truth_in"] for r in B.rows))}


def make(C):
    def sim_margin(c, t):
        z = P2.z25(np.array([x if x is not None else np.nan for x in (c["fi"] if t == "ice" else c["fg"])]))
        if c["chal6"] is None or c["lead6"] is None:
            return None
        zc, zl = z[c["chal6"]], z[c["lead6"]]
        if not (np.isfinite(zc) and np.isfinite(zl)):
            return None
        return float(zc - zl)

    def all_sims_agree(c):
        return all((sim_margin(c, t) is not None and sim_margin(c, t) > 0) for t in ("ice", "gl") if c["has_" + t])

    def any_sim_agrees(c):
        return any((sim_margin(c, t) is not None and sim_margin(c, t) > 0) for t in ("ice", "gl") if c["has_" + t])

    def cov_of(c, kind="cov"):
        li, ch = c["lead6"], c["chal6"]
        if li is None or ch is None:
            return None
        arrs = []
        for t in ("ice", "gl"):
            if not c["has_" + t]:
                continue
            arr = (c["ci"] if t == "ice" else c["cg"]) if kind == "cov" else (c["cic"] if t == "ice" else c["cgc"])
            vl, vc = arr[li], arr[ch]
            if vl is None or vc is None or not np.isfinite(vl) or not np.isfinite(vc):
                continue
            arrs.append(float(vc - vl))
        return float(np.mean(arrs)) if arrs else None

    def ladder_margin(c, kind="sim"):
        if c["set"] != "r8" or c["chal6"] is None or c["lead6"] is None:
            return None
        best = None
        for tag in ("ice", "gl"):
            arrs = c[f"{tag}_ce"] if kind == "sim" else c[f"{tag}_covce"]

            def drops(d):
                s20, s60 = d.get(20.0), d.get(60.0)
                return None if (s20 is None or s60 is None) else s20 - s60
            L = [drops(d) for d in arrs]
            if L[c["chal6"]] is None or L[c["lead6"]] is None:
                continue
            v = float(L[c["chal6"]] - L[c["lead6"]])
            best = v if best is None else max(best, v)  # any simulators' ladder says swap
        return best

    return sim_margin, all_sims_agree, any_sim_agrees, cov_of, ladder_margin


for mode in ("six", "sangl"):
    C = P2.build_context(B, FI, FG, mode=mode)
    sim_margin, all_sims_agree, any_sim_agrees, cov_of, ladder_margin = make(C)
    tag = {}
    tag["REF_N44"] = P2.gate_prices("REF_N44", C, lambda c: c["votes"] == 4)
    tag["REF_N34"] = P2.gate_prices("REF_N34", C, lambda c: (c["votes"] or 0) >= 3)
    tag["REF_N44_F"] = P2.gate_prices("REF_N44_F", C, lambda c: c["votes"] == 4 and (c["fused_margin"] or 0) > 0)
    tag["S1_strict"] = P2.gate_prices("S1 N44 AND all sims agree", C, lambda c: c["votes"] == 4 and all_sims_agree(c))
    tag["S1_any"] = P2.gate_prices("S1 N44 AND any sim agrees", C, lambda c: c["votes"] == 4 and any_sim_agrees(c))
    tag["S1_only"] = P2.gate_prices("S1b all sims agree (standalone)", C, all_sims_agree)
    tag["S1_any_only"] = P2.gate_prices("S1c any sim agrees (standalone)", C, any_sim_agrees)
    ref = {c["qk"]: c["votes"] == 4 for c in C}
    tag["S1_veto"] = P2.gate_prices("S1 veto of N44", C, lambda c: ref[c["qk"]] and not all_sims_agree(c))
    tag["S1_expand"] = P2.gate_prices("S1 expand beyond N44", C, lambda c: (not ref[c["qk"]]) and all_sims_agree(c))
    for t in (0.0, 0.02, 0.05):
        tag[f"S2_cov_{t}"] = P2.gate_prices(f"S2 N44 AND cov>{t}", C,
                                            lambda c, t=t: c["votes"] == 4 and (cov_of(c, "cov") or -9) > t)
    tag["S2_only"] = P2.gate_prices("S2b cov>0 (standalone)", C, lambda c: (cov_of(c, "cov") or -9) > 0)
    tag["S2c_only"] = P2.gate_prices("S2c covc>0 (standalone)", C, lambda c: (cov_of(c, "covc") or -9) > 0)
    tag["S2_veto"] = P2.gate_prices("S2 veto of N44 (drop cov<=0)", C,
                                    lambda c: ref[c["qk"]] and cov_of(c, "cov") is not None and cov_of(c, "cov") <= 0)
    for t in (0.0, 0.02, 0.05):
        tag[f"S3_sim_{t}"] = P2.gate_prices(f"S3 N44 AND ladder>{t}", C,
                                            lambda c, t=t: c["votes"] == 4 and (ladder_margin(c, "sim") or -9) > t)
    tag["S3_only"] = P2.gate_prices("S3b ladder>0 (standalone)", C, lambda c: (ladder_margin(c, "sim") or -9) > 0)
    tag["S3cov_only"] = P2.gate_prices("S3c cov-ladder>0 (standalone)", C, lambda c: (ladder_margin(c, "cov") or -9) > 0)

    def sim_mean(c):
        vals = [sim_margin(c, t) for t in ("ice", "gl") if c["has_" + t]]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None
    tag["NJ_S1"] = P2.noise_jitter("NJ S1", C, sim_mean, lambda c: (sim_mean(c) or -9) > 0)
    tag["NJ_S2"] = P2.noise_jitter("NJ S2", C, lambda c: cov_of(c, "cov"), lambda c: (cov_of(c, "cov") or -9) > 0)
    tag["NJ_S3"] = P2.noise_jitter("NJ S3", C, lambda c: ladder_margin(c, "sim"),
                                   lambda c: (ladder_margin(c, "sim") or -9) > 0)

    # per-set / weak-proxy breakdowns for the gates that fire at all
    for gname, fn in (("REF_N44", lambda c: c["votes"] == 4),
                      ("S1_only", all_sims_agree),
                      ("S1_any_only", any_sim_agrees),
                      ("S2_only", lambda c: (cov_of(c, "cov") or -9) > 0),
                      ("S3_only", lambda c: (ladder_margin(c, "sim") or -9) > 0)):
        tag["BYSET_" + gname] = P2.price_by_set(gname, C, fn, POL, n_jit=2000)
    OUT[mode] = tag
    print(f"=== mode {mode} done")

json.dump(OUT, open(W + "brsig_price_final.json", "w"), indent=1, default=float)
print("saved brsig_price_final.json")
