"""BR_SIG features: from the ICE/GL detail pickles + observed spectra to per-(qk, smiles) signal table.

Signals per candidate (mean over the query's covered spectra = positive [M+H]+/[M+Na]+ rows):
  <p>            entropy-sim (ice_ex_mean / gl_ex_mean, runner semantics); p in {ice, gl}
  <p>_cov        fragment-explanation coverage = observed normalized intensity matched by the candidate's
                 predicted peaks (binary credit, tol 0.01 Da / 20 ppm, runner clean_peaks semantics)
  <p>_covc       same with count credit (each observed peak counts 1)
  <p>_ce / <p>_cov_ce / <p>_covc_ce   per-CE values (r8 ladder; sum-path rows -> absent)
Writes work/brsig_feats_<p>.pkl: {qk: {smiles: {...}}}
"""
import json
import pickle
import sys

import numpy as np

sys.path.insert(0, r"C:/Users/adity/Downloads/Enveda/analysis/deepseek")
import brsig_ice_runner as IR  # clean_peaks / prep_query / entropy_sim constants (numba-jitted)

W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
FLOOR, TOPK, POWER, ENTW, TOL, PPM = IR.FLOOR, IR.TOPK, IR.POWER, IR.ENTW, IR.TOL, IR.PPM


def obs_prepped(mz, it, prec):
    m1, i1 = IR.clean_peaks(np.asarray(mz, float), np.asarray(it, float), float(prec), 0.001, 512, 2.0)
    return IR.prep_query(m1.astype(np.float64), i1.astype(np.float64), FLOOR, TOPK, POWER, ENTW)


def _match(pmz, qmz, tol=TOL, ppm=PPM):
    """For each observed m/z: any predicted peak within tol?  (pmz sorted not required)"""
    hit = np.zeros(len(qmz), bool)
    if len(pmz) == 0:
        return hit
    ps = np.sort(np.asarray(pmz, float))
    j = 0
    for i, m in enumerate(qmz):
        t = max(tol, m * ppm * 1e-6)
        while j < len(ps) and ps[j] < m - t:
            j += 1
        k = j
        while k < len(ps) and ps[k] <= m + t:
            hit[i] = True
            k += 1
        if k == j:      # predicted peaks moved past m - t without a hit; do not advance j for next m
            pass
    return hit


def coverages(qmz, qw, pmz, pit, tol=TOL, ppm=PPM):
    hit = _match(pmz, qmz, tol, ppm)
    tot = float(qw.sum())
    c_i = float(qw[hit].sum() / tot) if tot > 0 else 0.0
    c_c = float(hit.mean()) if len(hit) else 0.0
    return c_i, c_c


def spec_rows(qk, spec5, spec8):
    if qk in spec8.index:
        g = spec8.loc[[qk]]
        return [(float(x.precursor_mz), str(x.adduct), "positive", float(x.collision_energy_ev),
                 np.asarray(x.mzs, float), np.asarray(x.its, float)) for x in g.itertuples(index=False)]
    g = spec5.loc[[qk]]
    return [(float(x.precursor_mz), str(x.adduct), str(x.pol), None,
             np.asarray(x.mzs, float), np.asarray(x.its, float)) for x in g.itertuples(index=False)]


def build(p):
    import pandas as pd
    spec5 = pd.read_parquet(W + "r5_spectra.parquet").set_index("key")
    spec8 = pd.read_parquet(W + "r8_tims_spectra.parquet").set_index("key")
    import os
    detail = {}
    for suffix in ("", "2"):
        fn = W + f"brsig_{p}_out{suffix}.json.detail.pkl"
        if os.path.exists(fn):
            part = pickle.load(open(fn, "rb"))
            for k, v in part.items():
                detail.setdefault(k, {}).update(v)
            print("loaded", fn, len(part))
    print("merged detail mids:", len(detail))
    inp = json.load(open(W + f"brsig_{p}_in_all.json"))
    cands_of = {str(m["mid"]): [str(s) for s in m["cands"]] for m in inp}
    out = {}
    n_cov = n_zero = 0
    for mid, cands in cands_of.items():
        det = detail.get(mid)
        if det is None:
            continue
        rows = spec_rows(mid, spec5, spec8)
        cov_rows = [(i, r) for i, r in enumerate(rows)
                    if r[2] in ("positive", "pos", "+", "1") and r[1] in ("[M+H]+", "[M+Na]+")]
        prepped = {}
        for plan_i, (i, (prec, ad, pol, ce, mz, it)) in enumerate(cov_rows):
            qmz, qw = obs_prepped(mz, it, prec)
            prepped[plan_i] = (ce, qmz, qw)
        out[mid] = {}
        if not cov_rows:
            n_zero += 1
        for c in cands:
            rec = {f"{p}": None, f"{p}_cov": None, f"{p}_covc": None,
                   f"{p}_ce": {}, f"{p}_cov_ce": {}, f"{p}_covc_ce": {}}
            d = (det or {}).get(c)
            if d and d["per"]:
                sims, covs, covcs = [], [], []
                ce_s, ce_c, ce_cc = {}, {}, {}
                for si, cond, s, pmz, pit in d["per"]:
                    ce, qmz, qw = prepped[si]
                    ci_, cc_ = coverages(qmz, qw, pmz, pit)
                    sims.append(s)
                    covs.append(ci_)
                    covcs.append(cc_)
                    if ce is not None:
                        ce_s[ce] = s
                        ce_c[ce] = ci_
                        ce_cc[ce] = cc_
                rec = {f"{p}": float(np.mean(sims)) if sims else None,
                       f"{p}_cov": float(np.mean(covs)) if covs else None,
                       f"{p}_covc": float(np.mean(covcs)) if covcs else None,
                       f"{p}_ce": ce_s, f"{p}_cov_ce": ce_c, f"{p}_covc_ce": ce_cc}
            out[mid][c] = rec
        if cov_rows:
            n_cov += 1
    pickle.dump(out, open(W + f"brsig_feats_{p}.pkl", "wb"))
    print(p, "mids", len(out), "covered", n_cov, "uncovered", n_zero)


if __name__ == "__main__":
    for tag in sys.argv[1:] or ["ice", "gl"]:
        build(tag)
