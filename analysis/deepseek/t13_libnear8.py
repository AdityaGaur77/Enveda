"""T13 FINAL: library near-miss re-pricing with the notebook's own spectrum preparation.

Fix vs t13_libnear.py / _6.py: the query side is NOT L2 normalised in r5_spectra.parquet (raw
normalised intensities, max 1.0), while the shipped library amps are sqrt(max) then L2 per group
(`_nnet_lib_finish`). Comparing them directly inflates every cosine (values > 1 appeared). Here the
query is prepared exactly as kaggle/p514-kz build_spectra does: 0.01 Da bins -> per-bin max -> top 120
-> sqrt -> L2. Then the greedy matched sum is a true cosine in [0, 1].

Two definitions of the statistic:
  UNRESTRICTED  best cosine over every train-library group in +-10 ppm of the precursor.
                This is what kaggle/p531wcap cell 33 `ac.direct_match(lib, q)` sees (dm).
  RESTRICTED    best cosine over library groups whose structure is a candidate of the +-10 ppm pool
                window. This is `library_max()` in kaggle/manual/casmi26-v55-xform15-ONE-CELL.py
                and the column the notebook's `_weak_group` / shields read.

Arm: on near-miss lists (0.6 <= stat < 0.825) put the library hit at rank 1 (insert, as ExtLib does
when the hit is not listed). Prices are MRR@25 units over the 116 r5-clean lists; md5 halves;
>=2000-draw jitter control on the same fire count.
"""
import hashlib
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


def prep_query(mzs, its):
    """kaggle/p514-kz build_spectra, exactly: 0.01 Da bins, per-bin max, top 120, sqrt, L2."""
    m = np.asarray(mzs, float)
    w = np.asarray(its, float)
    b = np.rint(np.round(m, 2) * 100).astype(np.int64)
    order = np.lexsort((-w, b))
    b_s, w_s = b[order], w[order]
    first = np.ones(len(b_s), dtype=bool)
    first[1:] = b_s[1:] != b_s[:-1]
    ub, umax = b_s[first], w_s[first]
    strongest = np.argsort(-umax)[:120]
    ub, umax = ub[strongest], umax[strongest]
    amp = np.sqrt(umax)
    amp = amp / max(float(np.linalg.norm(amp)), 1e-12)
    o = np.argsort(ub)
    return ub[o] / 100.0, amp[o]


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


def build_spectra_stats():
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
    for ad in AD:
        o = np.argsort(lib[ad]["prec"], kind="stable")
        order[ad] = o
        sprec[ad] = np.asarray(lib[ad]["prec"])[o]

    res, log = {}, []
    for qk, g in sp.groupby("key"):
        p = pool.get(qk, set())
        bu = dict(cos=0.0, ik="", m=0, n=0)     # unrestricted
        br = dict(cos=0.0, ik="", m=0, n=0)     # restricted to pool candidates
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
            if not win:
                continue
            qm, qw = prep_query(r.mzs, r.its)
            lt = (qm, qw, prec)
            for gi in win:
                s, e = int(L["ptr"][gi]), int(L["ptr"][gi + 1])
                le = (np.asarray(L["bins"][s:e], float) / 100.0, np.asarray(L["amp"][s:e], float),
                      float(L["prec"][gi]))
                c, m = ns["modified_cosine"](le, lt)
                ik = str(L["ik"][gi])
                bu["n"] += 1
                if float(c) > bu["cos"]:
                    bu = dict(cos=float(c), ik=ik, m=int(m), n=bu["n"])
                if ik in p:
                    br["n"] += 1
                    if float(c) > br["cos"]:
                        br = dict(cos=float(c), ik=ik, m=int(m), n=br["n"])
        res[qk] = dict(u_cos=bu["cos"], u_ik=bu["ik"], u_m=bu["m"], u_n=bu["n"],
                       r_cos=br["cos"], r_ik=br["ik"], r_m=br["m"], r_n=br["n"])
        log.append((qk, bu["cos"], br["cos"]))
    st.ik = st.ik.astype(str)
    return res, smi_of


def price(name, base, fires, rng, note, key="cos"):
    """fires: qk -> smoke of the library hit. Insert at rank 1 (or move if listed)."""
    fmap = {d["qk"]: d for d in base}
    rows = []
    for qk, smi in fires.items():
        d = fmap[qk]
        t2 = new_rank(d, smi)
        rows.append(dict(qk=qk, delta=round(rr(t2) - rr(d["t"]), 6), t=d["t"], t2=t2,
                         stat=round(d[key], 4), in_list=bool(smi in d["S"]), h=d["h"],
                         truth_is_hit=bool(d["t"] and d["keys"][d["t"] - 1] == d["_hit_ik"])))
    deltas = {r["qk"]: r["delta"] for r in rows}
    all_d = np.array([deltas.get(d["qk"], 0.0) for d in base], float)
    units = float(all_d.sum())
    fired = [fmap[q] for q in [r["qk"] for r in rows]]
    null = []
    for _ in range(DRAWS):
        s = 0.0
        for d in fired:
            pick = [c for c, k in zip(d["S"], d["keys"])
                    if not (d["t"] and k == d["keys"][d["t"] - 1])]
            if not pick:
                continue
            s += rr(new_rank(d, pick[int(rng.integers(len(pick)))])) - rr(d["t"])
        null.append(s)
    null = np.asarray(null)
    return dict(name=name, note=note, fires=len(fires),
                fix=int(sum(r["delta"] > 1e-12 for r in rows)),
                hurt=int(sum(r["delta"] < -1e-12 for r in rows)),
                neutral=int(sum(abs(r["delta"]) <= 1e-12 for r in rows)),
                in_list=int(sum(r["in_list"] for r in rows)),
                truth_is_hit=int(sum(r["truth_is_hit"] for r in rows)),
                units=round(units, 6), per_list=round(units / len(base), 6),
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
    res, smi_of = build_spectra_stats()
    T = pd.DataFrame([dict(qk=k, **v) for k, v in res.items()])
    T["u_smi"] = T.u_ik.map(smi_of).fillna("")
    T["r_smi"] = T.r_ik.map(smi_of).fillna("")
    T.to_parquet(W / "t13_libnear_final_stats.parquet", index=False)

    for d in Q + Qn:
        r = res.get(d["qk"], dict(u_cos=0.0, u_ik="", u_m=0, r_cos=0.0, r_ik="", r_m=0))
        d["uc"] = float(r["u_cos"]); d["rc"] = float(r["r_cos"])
        d["u_near"] = 0.6 <= d["uc"] < 0.825
        d["r_near"] = 0.6 <= d["rc"] < 0.825

    def band(base, k):
        v = np.array([d[k] for d in base])
        return dict(exact_zero=int((v == 0).sum()),
                    bins=np.histogram(v, bins=[0, 1e-9, 0.3, 0.6, 0.7, 0.825, 0.9, 1.01])[0].tolist(),
                    q={str(q): round(float(np.quantile(v, q)), 3) for q in (0.5, 0.75, 0.9, 0.99)},
                    above1=int((v > 1.0001).sum()))

    near_u = [d for d in Q if d["u_near"]]
    near_r = [d for d in Q if d["r_near"]]
    near_u_nn = [d for d in Qn if d["u_near"]]
    near_r_nn = [d for d in Qn if d["r_near"]]
    out = dict(
        lists=len(Q), halves=dict(fit=sum(d["h"] == 0 for d in Q), test=sum(d["h"] == 1 for d in Q)),
        dist_unrestricted=band(Q, "uc"), dist_restricted=band(Q, "rc"),
        near_counts=dict(unrestricted_san=len(near_u), restricted_san=len(near_r),
                         unrestricted_nn=len(near_u_nn), restricted_nn=len(near_r_nn)),
        near_truth_rank=dict(unrestricted=dict(Counter(d["t"] for d in near_u)),
                             restricted=dict(Counter(d["t"] for d in near_r)),
                             restricted_nn=dict(Counter(d["t"] for d in near_r_nn))),
        near_hit_is_truth=dict(unrestricted=sum(1 for d in near_u if d["t"] and
                                                d["keys"][d["t"] - 1] == res[d["qk"]]["u_ik"]),
                               restricted=sum(1 for d in near_r if d["t"] and
                                              d["keys"][d["t"] - 1] == res[d["qk"]]["r_ik"])),
        near_leader_right=dict(unrestricted=sum(1 for d in near_u if d["t"] == 1),
                               restricted=sum(1 for d in near_r if d["t"] == 1)),
        truth_in_library=sum(1 for d in Q if d["t"] and res[d["qk"]]["u_ik"] == d["keys"][d["t"] - 1]),
        seconds=round(time.time() - t0, 1))

    def fires(base, k, smikey, cond=None):
        f = {}
        for d in base:
            r = res[d["qk"]]
            smi = smi_of.get(r[smikey], "")
            if not smi:
                continue
            if cond and not cond(d, r):
                continue
            f[d["qk"]] = smi
        return f

    for d in Q + Qn:
        r = res[d["qk"]]
        d["_hit_ik"] = r["r_ik"]; d["_hit_smi"] = smi_of.get(r["r_ik"], "")

    arms = [
        price("U1 unrestricted 0.6-0.825 -> rank 1 (san)", Q,
              fires(Q, "uc", "u_ik", lambda d, r: 0.6 <= d["uc"] < 0.825), rng,
              "what cell 33 ac.direct_match sees", "uc"),
        price("U2 same on nn+pop order", Qn,
              fires(Qn, "uc", "u_ik", lambda d, r: 0.6 <= d["uc"] < 0.825), rng,
              "sensitivity", "uc"),
        price("R1 production library_max 0.6-0.825 -> rank 1 (san)", Q,
              fires(Q, "rc", "r_ik", lambda d, r: 0.6 <= d["rc"] < 0.825), rng,
              "pool-restricted statistic", "rc"),
        price("R2 same on nn+pop order", Qn,
              fires(Qn, "rc", "r_ik", lambda d, r: 0.6 <= d["rc"] < 0.825), rng,
              "sensitivity", "rc"),
        price("R3 R2 + >=4 matched peaks", Qn,
              fires(Qn, "rc", "r_ik", lambda d, r: 0.6 <= d["rc"] < 0.825 and r["r_m"] >= 4), rng,
              "ExtLib EXTLIB_K=4 floor", "rc"),
        price("R4 R2 + 0.7-0.825 only", Qn,
              fires(Qn, "rc", "r_ik", lambda d, r: 0.7 <= d["rc"] < 0.825), rng,
              "confident half of the band", "rc"),
    ]
    oracle = {}
    for nm, base, k in (("unrestricted_san", Q, "uc"), ("restricted_san", Q, "rc"),
                        ("restricted_nn", Qn, "rc")):
        near = [d for d in base if 0.6 <= d[k] < 0.825]
        oracle[nm] = dict(n=len(near), present=sum(1 for d in near if d["t"] > 0),
                          ceilling=round(sum(1.0 - rr(d["t"]) for d in near if d["t"] > 0), 4),
                          ceiling_per_list=round(sum(1.0 - rr(d["t"]) for d in near if d["t"] > 0) / len(base), 5),
                          already_rank1=sum(1 for d in near if d["t"] == 1))

    json.dump(dict(diagnostics=out, arms=arms, oracle=oracle),
              open(W / "t13_libnear_final.json", "w", encoding="utf8"), indent=1, default=str)
    print(json.dumps(out, indent=1, default=str))
    print()
    print(json.dumps(oracle, indent=1, default=str))
    print()
    for a in arms:
        print({k: a[k] for k in ("name", "fires", "fix", "hurt", "neutral", "in_list", "truth_is_hit",
                                 "units", "per_list", "half0", "half1", "null_mean", "null_p95", "null_p_ge")})
    print()
    for a in arms:
        print("--", a["name"])
        for r in a["rows"]:
            print("  ", r)
    print("seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
