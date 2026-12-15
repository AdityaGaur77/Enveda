"""T13 part 6: the PRODUCTION definition of library_max.

kaggle/manual/casmi26-v55-xform15-ONE-CELL.py `library_max()` computes
    best cosine over library spectra whose structure is a candidate of the +-10 ppm pool window
    (`sids = {P.train_sid[c] for c in P.window(target, ppm_win)}`).
Part 1-5 used the unrestricted max over every train-library group in the window, which is a strict
upper bound: it can score a structure that is not a candidate at all. This script rebuilds the value
with the pool restriction and prices the near-miss arm on it.

Scorer: the notebook's modified_cosine over the anlib/train_full consensus groups (identical to
an_lib_build / kaggle/p514-kz). The engine's own spmod.search (entropy-weighted, topk) is not
available offline; validated separately against work/out_v69-fair*/rank_rows.lib_max.
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
from an_lib_build import load_part, notebook_nnet  # noqa: E402

DRAWS = 2000
SEED = 1211
AD = ("[M+H]+", "[M-H]-")
PPM = 10.0


def rr(t):
    return 1.0 / t if 1 <= t <= 25 else 0.0


def new_rank(d, smiles):
    L = list(d["S"])
    if smiles in L:
        j = L.index(smiles)
        new = [smiles] + [s for i, s in enumerate(L) if i != j]
    else:
        new = [smiles] + L
    if d["t"] == 0:
        return 0
    tk = d["keys"][d["t"] - 1]
    truth_smi = next(s for s, k in zip(d["S"], d["keys"]) if k == tk)
    return new.index(truth_smi) + 1 if truth_smi in new else 0


def build_restricted():
    cl = pd.read_parquet(W / "r5_clean150.parquet")
    clean = set(cl.key.astype(str))
    sp = pd.read_parquet(W / "r5_spectra.parquet")
    sp = sp[sp.key.astype(str).isin(clean)].copy()
    sp["key"] = sp.key.astype(str)
    pc = pd.read_parquet(W / "r5_pool_cands2_all.parquet")
    pc["qk"] = pc.qk.astype(str)
    pc["skey"] = pc.skey.astype(str)
    pc = pc[pc.qk.isin(clean)]
    pool = {}
    for qk, sk in zip(pc.qk, pc.skey):
        pool.setdefault(qk, set()).add(sk)

    lib, _ = load_part("train_full")
    st = pd.read_parquet(W / "anlib/train_full_struct.parquet")
    smi_of = dict(zip(st.ik.astype(str), st.smiles.astype(str)))
    ns = notebook_nnet()
    order, sprec = {}, {}
    gid = {}
    for ad in AD:
        L = lib[ad]
        o = np.argsort(L["prec"], kind="stable")
        order[ad] = o
        sprec[ad] = np.asarray(L["prec"])[o]
        gid[ad] = {}
        for gi, ik in enumerate(L["ik"]):
            gid[ad].setdefault(str(ik), []).append(int(gi))

    out, rows = {}, []
    for qk, g in sp.groupby("key"):
        p = pool.get(qk, set())
        best = dict(cos=0.0, ik="", matches=0, adduct="", n_pool_lib=0, n_scored=0)
        for _, r in g.iterrows():
            ad = str(r.adduct)
            if ad not in AD or not np.isfinite(r.precursor_mz):
                continue
            L = lib[ad]
            prec = float(r.precursor_mz)
            tol = prec * PPM * 1e-6
            a = np.searchsorted(sprec[ad], prec - tol, "left")
            b = np.searchsorted(sprec[ad], prec + tol, "right")
            win = [int(x) for x in order[ad][a:b]]
            # the engine restriction: only library structures that are candidates in this window
            cand = [gi for gi in win if str(L["ik"][gi]) in p]
            best["n_pool_lib"] = max(best["n_pool_lib"], len(cand))
            if not cand:
                continue
            lt = (np.asarray(r.mzs, float), np.asarray(r.its, float), prec)
            for gi in cand:
                s, e = int(L["ptr"][gi]), int(L["ptr"][gi + 1])
                le = (np.asarray(L["bins"][s:e], float) / 100.0, np.asarray(L["amp"][s:e], float),
                      float(L["prec"][gi]))
                c, m = ns["modified_cosine"](le, lt)
                best["n_scored"] += 1
                if float(c) > best["cos"]:
                    best = dict(cos=float(c), ik=str(L["ik"][gi]), matches=int(m), adduct=ad,
                                n_pool_lib=best["n_pool_lib"], n_scored=best["n_scored"])
        out[qk] = best
        rows.append(dict(qk=qk, **{k: v for k, v in best.items()}, smiles=smi_of.get(best["ik"], "")))
    return out, pd.DataFrame(rows)


def price(name, base, fires, region, rng, note):
    fmap = {d["qk"]: d for d in base}
    rows = []
    for qk, smi in fires.items():
        d = fmap[qk]
        t2 = new_rank(d, smi)
        rows.append(dict(qk=qk, delta=round(rr(t2) - rr(d["t"]), 6), t=d["t"], t2=t2,
                         libmax=round(d["libmax"], 4), in_list=bool(smi in d["S"]),
                         truth_is_hit=bool(d["t"] and d["keys"][d["t"] - 1] == d["_hit_ik"]), h=d["h"]))
    deltas = {r["qk"]: r["delta"] for r in rows}
    all_d = np.array([deltas.get(d["qk"], 0.0) for d in base], float)
    units = float(all_d.sum())
    qs = sorted(fmap[q] for q in [r["qk"] for r in rows])
    null = []
    for _ in range(DRAWS):
        # same number of fired lists, drawn from the region; promote a random non-truth structure
        # that is in the list (a move, like the rule) -- the fair null for this arm.
        pick = [qs[int(rng.integers(len(qs)))] for _ in range(len(qs))] if qs else []
        s = 0.0
        for d in pick:
            if d["t"] == 0 or len(d["S"]) < 2:
                continue
            j = int(rng.integers(len(d["S"])))
            if j == d["t"] - 1:
                continue
            smi = d["S"][j]
            s += rr(new_rank(d, smi)) - rr(d["t"])
        null.append(s)
    null = np.asarray(null)
    return dict(name=name, note=note, region=len(region), fires=len(fires),
                fix=int(sum(r["delta"] > 1e-12 for r in rows)),
                hurt=int(sum(r["delta"] < -1e-12 for r in rows)),
                neutral=int(sum(abs(r["delta"]) <= 1e-12 for r in rows)),
                in_list=int(sum(r["in_list"] for r in rows)),
                truth_is_hit=int(sum(r["truth_is_hit"] for r in rows)),
                units=round(units, 6),
                half0=round(float(all_d[[d["h"] == 0 for d in base]].sum()), 6),
                half1=round(float(all_d[[d["h"] == 1 for d in base]].sum()), 6),
                null_mean=round(float(null.mean()), 6),
                null_p95=round(float(np.quantile(null, 0.95)), 6),
                null_p_ge=round(float((np.sum(null >= units - 1e-12) + 1) / (len(null) + 1)), 6),
                rows=rows)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    import n1_leakfree as n1
    c41 = n1.load_c41()
    Q, _ = n1.load_lists(c41, "san")
    Qn, _ = n1.load_lists(c41, "nnpop")
    libmax, R = build_restricted()
    R.to_parquet(W / "t13_libnear_restricted.parquet", index=False)
    for d in Q + Qn:
        b = libmax.get(d["qk"], dict(cos=0.0, ik="", smiles="", matches=0, n_pool_lib=0, n_scored=0))
        d["libmax"] = round(float(b["cos"]), 6)
        d["_hit_ik"] = str(b["ik"])
        d["_hit_smi"] = str(b.get("smiles", ""))
        d["_hit_m"] = int(b["matches"])
        d["_np_lib"] = int(b["n_pool_lib"])
        d["near"] = 0.6 <= d["libmax"] < 0.825
        d["band"] = ("0.6-0.7" if 0.6 <= d["libmax"] < 0.7 else "0.7-0.825" if 0.7 <= d["libmax"] < 0.825
                     else ">=0.825" if d["libmax"] >= 0.825 else "<0.6")

    def band_tbl(base):
        return {b: dict(n=sum(1 for d in base if d["band"] == b),
                        rank1=sum(1 for d in base if d["band"] == b and d["t"] == 1),
                        present=sum(1 for d in base if d["band"] == b and d["t"] > 0),
                        hit_is_truth=sum(1 for d in base if d["band"] == b and d["t"] and
                                         d["keys"][d["t"] - 1] == d["_hit_ik"]))
                for b in ("<0.6", "0.6-0.7", "0.7-0.825", ">=0.825")}

    diag = dict(lists=len(Q), halves=dict(fit=sum(d["h"] == 0 for d in Q), test=sum(d["h"] == 1 for d in Q)),
                n_pool_lib_quantiles={str(q): round(float(np.quantile([d["_np_lib"] for d in Q], q)), 2)
                                      for q in (0.25, 0.5, 0.75, 0.9)},
                queries_with_in_pool_library=sum(1 for d in Q if d["_np_lib"] > 0),
                bands_san=band_tbl(Q), bands_nnpop=band_tbl(Qn),
                band_hist=dict(Counter(d["band"] for d in Q)),
                near_n=sum(d["near"] for d in Q),
                near_present=sum(1 for d in Q if d["near"] and d["t"] > 0),
                near_rank1=sum(1 for d in Q if d["near"] and d["t"] == 1),
                near_hit_is_truth=sum(1 for d in Q if d["near"] and d["t"] and d["keys"][d["t"] - 1] == d["_hit_ik"]),
                near_hit_in_list=sum(1 for d in Q if d["near"] and d["_hit_smi"] in d["S"]),
                seconds=round(time.time() - t0, 1))

    near = [d for d in Q if d["near"] and len(d["S"]) >= 2]
    near2 = [d for d in Qn if d["near"] and len(d["S"]) >= 2]
    f_all = {d["qk"]: d["_hit_smi"] for d in near if d["_hit_smi"] and d["_hit_smi"] in d["S"]}
    f_m4 = {d["qk"]: d["_hit_smi"] for d in near if d["_hit_smi"] in d["S"] and d["_hit_m"] >= 4}
    f_hi = {d["qk"]: d["_hit_smi"] for d in near if d["_hit_smi"] in d["S"] and d["libmax"] >= 0.7}
    f_lo = {d["qk"]: d["_hit_smi"] for d in near if d["_hit_smi"] in d["S"] and d["libmax"] < 0.7}
    f_nn = {d["qk"]: d["_hit_smi"] for d in near2 if d["_hit_smi"] and d["_hit_smi"] in d["S"]}
    # the honest proto-idea: fire only when the library says the leader is worse than the hit
    f_disagree = {}
    for d in near:
        if d["_hit_smi"] not in d["S"]:
            continue
        lead = d["S"][0]
        if lead == d["_hit_smi"]:
            continue
        f_disagree[d["qk"]] = d["_hit_smi"]

    res = [
        price("R1 in-pool library hit -> rank 1 (0.6-0.825)", Q, f_all, near, rng, "production definition"),
        price("R2 R1 + >=4 matched peaks", Q, f_m4, near, rng, "ExtLib-style floor"),
        price("R3 sub-band 0.7-0.825", Q, f_hi, near, rng, "close half"),
        price("R4 sub-band 0.6-0.7", Q, f_lo, near, rng, "far half"),
        price("R5 R1 on nn+pop order", Qn, f_nn, near2, rng, "sensitivity"),
        price("R6 R1 and leader != hit", Q, f_disagree, near, rng, "library disagrees with the list"),
    ]
    out = dict(diagnostics=diag, results=res)
    (W / "t13_libnear6.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf8")
    print(json.dumps(diag, indent=1, default=str))
    print()
    for r in res:
        print({k: r[k] for k in ("name", "fires", "fix", "hurt", "neutral", "in_list", "truth_is_hit",
                                 "units", "half0", "half1", "null_mean", "null_p95", "null_p_ge")})
    print()
    print("R1 rows:")
    for r in res[0]["rows"]:
        print(r)
    print("wrote", W / "t13_libnear6.json", "seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
