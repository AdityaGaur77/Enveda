import sys
sys.path.insert(0, r"C:/Users/adity/Downloads/Enveda/analysis/deepseek")
import json
import pickle
import numpy as np
import brsig_price2 as P2

W = P2.W
B = P2.Bench()
FG = pickle.load(open(W + "brsig_feats_gl.pkl", "rb"))
OUT = {}
for mode in ("six", "sangl"):
    C = P2.build_context(B, {}, FG, mode=mode)
    tag = {}

    def sim_margin(c, t):
        z = P2.z25(np.array([x if x is not None else np.nan for x in (c["fi"] if t == "ice" else c["fg"])]))
        if c["chal6"] is None:
            return None
        zc, zl = z[c["chal6"]], z[c["lead6"]]
        if not (np.isfinite(zc) and np.isfinite(zl)):
            return None
        return float(zc - zl)

    def all_sims_agree(c):
        return all((sim_margin(c, t) is not None and sim_margin(c, t) > 0) for t in ("ice", "gl") if c["has_" + t])

    def any_sim_agrees(c):
        return any((sim_margin(c, t) is not None and sim_margin(c, t) > 0) for t in ("ice", "gl") if c["has_" + t])

    def cov_of(c, kind="ci"):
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

    tag["REF_N44"] = P2.gate_prices("REF_N44", C, lambda c: c["votes"] == 4)
    tag["REF_N34"] = P2.gate_prices("REF_N34", C, lambda c: (c["votes"] or 0) >= 3)
    tag["REF_N44_F"] = P2.gate_prices("REF_N44_F", C, lambda c: c["votes"] == 4 and (c["fused_margin"] or 0) > 0)
    tag["S1_strict"] = P2.gate_prices("S1 N44+all sims", C, lambda c: c["votes"] == 4 and all_sims_agree(c))
    tag["S1_any"] = P2.gate_prices("S1 N44+any sim", C, lambda c: c["votes"] == 4 and any_sim_agrees(c))
    tag["S1_only"] = P2.gate_prices("S1b sims all agree", C, all_sims_agree)
    ref = {c["qk"]: c["votes"] == 4 for c in C}
    veto = {c["qk"]: ref[c["qk"]] and not all_sims_agree(c) for c in C}
    exp = {c["qk"]: (not ref[c["qk"]]) and all_sims_agree(c) for c in C}
    tag["S1_veto"] = P2.gate_prices("S1 veto of N44", C, lambda c: veto[c["qk"]])
    tag["S1_expand"] = P2.gate_prices("S1 expand beyond N44", C, lambda c: exp[c["qk"]])
    for t in (0.0, 0.02, 0.05):
        tag[f"S2_cov_{t}"] = P2.gate_prices(f"S2 N44+cov>{t}", C,
                                            lambda c, t=t: c["votes"] == 4 and (cov_of(c, "cov") or -9) > t)
    tag["S2_only"] = P2.gate_prices("S2b cov>0 only", C, lambda c: (cov_of(c, "cov") or -9) > 0)
    tag["S2c_only"] = P2.gate_prices("S2c covc>0 only", C, lambda c: (cov_of(c, "covc") or -9) > 0)
    # veto of N44 by coverage (drop N44 fires whose coverage prefers the leader)
    veto2 = {c["qk"]: ref[c["qk"]] and cov_of(c, "cov") is not None and cov_of(c, "cov") <= 0 for c in C}
    tag["S2_veto"] = P2.gate_prices("S2 veto of N44 (cov<=0)", C, lambda c: veto2[c["qk"]])
    # S3 ladder (gl per-CE sims; r8 only)
    def ladder_margin(c, kind="sim"):
        if c["set"] != "r8" or c["chal6"] is None or c["lead6"] is None:
            return None
        arrs = c["gl_ce"] if kind == "sim" else c["gl_covce"]

        def drops(d):
            s20, s60 = d.get(20.0), d.get(60.0)
            return None if (s20 is None or s60 is None) else s20 - s60
        L = [drops(d) for d in arrs]
        if L[c["chal6"]] is None or L[c["lead6"]] is None:
            return None
        return float(L[c["chal6"]] - L[c["lead6"]])
    for t in (0.0, 0.02, 0.05):
        tag[f"S3_sim_{t}"] = P2.gate_prices(f"S3 N44+ladder>{t}", C,
                                            lambda c, t=t: c["votes"] == 4 and (ladder_margin(c, "sim") or -9) > t)
    tag["S3_only"] = P2.gate_prices("S3b ladder>0 only", C, lambda c: (ladder_margin(c, "sim") or -9) > 0)
    for t in (0.0, 0.02, 0.05):
        tag[f"S3cov_{t}"] = P2.gate_prices(f"S3 N44+covladder>{t}", C,
                                           lambda c, t=t: c["votes"] == 4 and (ladder_margin(c, "cov") or -9) > t)
    tag["S3cov_only"] = P2.gate_prices("S3c covladder>0 only", C, lambda c: (ladder_margin(c, "cov") or -9) > 0)
    # noise-jitter controls on the continuous values
    def sim_mean(c):
        vals = [sim_margin(c, t) for t in ("ice", "gl") if c["has_" + t]]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None
    tag["NJ_S1"] = P2.noise_jitter("NJ S1 sim margin", C, sim_mean, lambda c: (sim_mean(c) or -9) > 0)
    tag["NJ_S2"] = P2.noise_jitter("NJ S2 cov margin", C, lambda c: cov_of(c, "cov"),
                                   lambda c: (cov_of(c, "cov") or -9) > 0)
    tag["NJ_S3"] = P2.noise_jitter("NJ S3 ladder margin", C, lambda c: ladder_margin(c, "sim"),
                                   lambda c: (ladder_margin(c, "sim") or -9) > 0)
    OUT[mode] = tag
json.dump(OUT, open(W + "brsig_price_glonly.json", "w"), indent=1, default=float)
print("saved brsig_price_glonly.json")
