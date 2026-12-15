"""BR_SIG build: bench master table + ICEBERG/GLACIER runner inputs for the r5 (150 clean + extra)
and r8 (timsTOF 104) non-example lists. Writes:
  work/brsig_bench.pkl        one row per scored query (truth, baseline fused ranks, spectra refs)
  work/brsig_ice_in_<set>.json / work/brsig_gl_in_<set>.json   runner inputs (covered spectra rows)
Baseline = e160 4-scorer z-fusion (v10 .48 / v9 .22 / cp .16 / v11 .14) over the scored prefix (depth 300),
the same fusion r5_deep validated and the board's swap cell z-scores over the top-25.
"""
import json
import pickle
import hashlib

import numpy as np
import pandas as pd

W = "analysis/deepseek/work/"
WABS = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
WLAM = dict(v10=0.48, v9=0.22, cp=0.16, v11=0.14)
MODELS = ["v10", "v9", "cp", "v11"]
TOPN = 25


def zlist(v):
    a = np.asarray(v, float)
    ok = np.isfinite(a)
    if ok.sum() < 2:
        return np.where(ok, 0.0, np.nan)
    mu, sd = a[ok].mean(), a[ok].std()
    if sd < 1e-9:
        return np.where(ok, 0.0, np.nan)
    return np.where(ok, (a - mu) / sd, np.nan)


def md5_half(s):
    return "fit" if int(hashlib.md5(str(s).encode()).hexdigest(), 16) % 2 == 0 else "test"


def load_set(tag, pkl, truth_map, spectra, leak=None):
    S = pd.read_pickle(W + pkl)
    rows = []
    for r in S["rows"]:
        qk = str(r["qk"])
        if leak and qk in leak:
            continue
        t = truth_map.get(qk)
        if t is None:
            continue
        keys = [str(k) for k in r["keys"]]
        smis = [str(s) for s in r["smiles"]]
        n = min(300, len(keys))
        # dedupe by smiles keeping first occurrence (the runner needs unique cands)
        seen, idx = {}, []
        for i, s in enumerate(smis[:n]):
            if s not in seen:
                seen[s] = i
                idx.append(i)
        keys2 = [keys[i] for i in idx]
        smis2 = [smis[i] for i in idx]
        Z = {m: zlist(np.asarray(r[m][:n], float)[idx]) for m in MODELS}
        fused = np.zeros(len(idx))
        ok_any = np.zeros(len(idx), bool)
        for m in MODELS:
            z = Z[m]
            ok = np.isfinite(z)
            ok_any |= ok
            fused += WLAM[m] * np.where(ok, z, 0.0)
        fused = np.where(ok_any, fused, np.nan)
        order = np.argsort(-np.nan_to_num(fused, nan=-1e9), kind="stable")
        rank1 = int(order[0])
        trank = None
        if t in keys2:
            trank = int(np.where(np.asarray(keys2)[order] == t)[0][0]) + 1
        rows.append(dict(
            qk=qk, set=tag, half=md5_half(qk), n=len(idx), keys=keys2, smis=smis2,
            truth=t, truth_in=t in keys2, trank=trank,
            fused=fused, Z=Z,
            lead_i=int(order[0]), chal_i=int(order[1]) if len(idx) > 1 else None,
        ))
    return rows


def spectra_rows(qk, spec, ce_col):
    g = spec[spec.key == qk]
    out = []
    for x in g.itertuples(index=False):
        row = dict(adduct=str(x.adduct), pol=str(x.pol) if hasattr(x, "pol") else "positive",
                   prec=float(x.precursor_mz), mz=np.asarray(x.mzs, float), it=np.asarray(x.its, float))
        if ce_col is not None:
            ce = getattr(x, ce_col)
            row["ce"] = float(ce) if ce is not None and np.isfinite(float(ce)) else None
        out.append(row)
    return out


def runner_input(rows, spectra, ce_col):
    """Covered rows only (positive mode, adduct in [M+H]+/[M+Na]+): what ICE/GL score."""
    inp, meta = [], {}
    for r in rows:
        sp = spectra_rows(r["qk"], spectra, ce_col)
        cov = [s for s in sp if s["pol"] in ("positive", "pos", "+", "1") and s["adduct"] in ("[M+H]+", "[M+Na]+")]
        js = []
        for s in cov:
            j = dict(mz=[float(x) for x in s["mz"]], it=[float(x) for x in s["it"]], prec=s["prec"],
                     adduct=s["adduct"], mode="positive")
            if s.get("ce") is not None:
                j["ce"] = s["ce"]
            js.append(j)
        meta[r["qk"]] = dict(n_spec_all=len(sp), n_spec_cov=len(js),
                             adducts=sorted({s["adduct"] for s in sp}),
                             ces=sorted({s["ce"] for s in cov if s.get("ce") is not None}))
        inp.append(dict(mid=r["qk"], cands=list(r["smis"][:TOPN]), spectra=js))
    return inp, meta


def main():
    q5 = pd.read_parquet(W + "r5_queries2.parquet")
    t5 = {str(r.key): str(r.truth_skey) for r in q5.itertuples(index=False)}
    q8 = pd.read_parquet(W + "r8_tims_queries.parquet")
    t8 = {str(r.key): str(r.score_key_tautomer) for r in q8.itertuples(index=False)}
    leak = set(open(W + "r5_leak_scored.txt").read().split())

    r5 = load_set("r5", "r5_scores_300.pkl", t5, None, leak=None)
    r5x = load_set("r5x", "r5_scores_300_extra.pkl", t5, None, leak=leak)
    r8 = load_set("r8", "r8_tims_scores_300.pkl", t8, None, leak=None)

    spec5 = pd.read_parquet(W + "r5_spectra.parquet")
    spec8 = pd.read_parquet(W + "r8_tims_spectra.parquet")

    for tag, rows in (("r5", r5), ("r5x", r5x)):
        inp, meta = runner_input(rows, spec5, None)
        json.dump(inp, open(WABS + f"brsig_ice_in_{tag}.json", "w"))
        json.dump(inp, open(WABS + f"brsig_gl_in_{tag}.json", "w"))
        pickle.dump(meta, open(WABS + f"brsig_specmeta_{tag}.pkl", "wb"))
    inp, meta = runner_input(r8, spec8, "collision_energy_ev")
    json.dump(inp, open(WABS + "brsig_ice_in_r8.json", "w"))
    json.dump(inp, open(WABS + "brsig_gl_in_r8.json", "w"))
    pickle.dump(meta, open(WABS + "brsig_specmeta_r8.pkl", "wb"))

    # spectra mass facts into the bench table (for the adduct-set signal; all rows, covered or not)
    specmap = {}
    for qk, g in spec5.groupby("key"):
        specmap[str(qk)] = [(str(x.adduct), float(x.precursor_mz), None,
                             float(np.asarray(x.mzs, float).max()) if len(x.mzs) else 0.0)
                            for x in g.itertuples(index=False)]
    for qk, g in spec8.groupby("key"):
        specmap[str(qk)] = [(str(x.adduct), float(x.precursor_mz), float(x.collision_energy_ev),
                             float(np.asarray(x.mzs, float).max()) if len(x.mzs) else 0.0)
                            for x in g.itertuples(index=False)]

    bench = []
    for r in r5 + r5x + r8:
        bench.append(dict(qk=r["qk"], set=r["set"], half=r["half"], n=r["n"], truth=r["truth"],
                          truth_in=r["truth_in"], trank=r["trank"], lead_i=r["lead_i"], chal_i=r["chal_i"],
                          specs=specmap.get(r["qk"], [])))
    pd.DataFrame(bench).to_pickle(WABS + "brsig_bench.pkl")
    for tag, rows in (("r5", r5), ("r5x", r5x), ("r8", r8)):
        ti = sum(r["truth_in"] for r in rows)
        print(f"{tag:4s} queries {len(rows):3d} truth-in-prefix {ti:3d}")
    print("inputs written")


if __name__ == "__main__":
    main()
