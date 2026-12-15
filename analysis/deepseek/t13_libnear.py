"""T13_LIBNEAR: price 'promote the train-library top hit to rank 1 on library near-miss lists'
on the r5-clean leak-free bench.

Reconstruction:
  library_max(q) = max over the query's [M+H]+/[M-H]+ spectra and over train-library consensus
  groups inside +-10 ppm of the query precursor of the notebook's exact modified cosine
  (kaggle/p514-kz `modified_cosine`, the same reducer anlib/train_full is built with).
  That is the engine's `lib_max` without the engine (pc_join.library_max is the same argmax).
Outputs analysis/deepseek/work/t13_libnear.json + compact stdout.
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
sys.path.insert(0, str(ROOT / "kaggle/tools"))
from an_lib_build import load_part, notebook_nnet  # noqa: E402

DRAWS = 2000
SEED = 1211
AD = ("[M+H]+", "[M-H]-")
PPM = 10.0


def half(qk):
    return int(hashlib.md5(qk.encode()).hexdigest(), 16) % 2


def rr(t):
    return 1.0 / t if 1 <= t <= 25 else 0.0


def build_library_max():
    cl = pd.read_parquet(W / "r5_clean150.parquet")
    clean = set(cl.key.astype(str))
    sp = pd.read_parquet(W / "r5_spectra.parquet")
    sp = sp[sp.key.astype(str).isin(clean)].copy()
    sp["key"] = sp.key.astype(str)
    lib, st = load_part("train_full")
    ns = notebook_nnet()
    order, sprec = {}, {}
    for ad in AD:
        L = lib[ad]
        o = np.argsort(L["prec"], kind="stable")
        order[ad] = o
        sprec[ad] = np.asarray(L["prec"])[o]
    out = {}
    cos_log = []
    for qk, g in sp.groupby("key"):
        best = dict(cos=0.0, ik="", smiles="", matches=0, adduct="", prec=float("nan"), n_win=0, n_cand=0)
        for _, r in g.iterrows():
            ad = str(r.adduct)
            if ad not in AD or not np.isfinite(r.precursor_mz):
                continue
            L = lib[ad]
            prec = float(r.precursor_mz)
            tol = prec * PPM * 1e-6
            a = np.searchsorted(sprec[ad], prec - tol, "left")
            b = np.searchsorted(sprec[ad], prec + tol, "right")
            gids = order[ad][a:b]
            best["n_win"] = max(best["n_win"], int(len(gids)))
            if len(gids) == 0:
                continue
            lt = (np.asarray(r.mzs, float), np.asarray(r.its, float), prec)
            for gi in gids:
                gi = int(gi)
                s, e = int(L["ptr"][gi]), int(L["ptr"][gi + 1])
                le = (np.asarray(L["bins"][s:e], float) / 100.0, np.asarray(L["amp"][s:e], float),
                      float(L["prec"][gi]))
                c, m = ns["modified_cosine"](le, lt)
                ik = str(L["ik"][gi])
                cos_log.append((qk, ad, ik, float(c), int(m)))
                if float(c) > best["cos"]:
                    best = dict(cos=float(c), ik=ik, smiles=str(st.get(ik, "")), matches=int(m), adduct=ad,
                                prec=float(L["prec"][gi]), n_win=int(len(gids)), n_cand=0)
        out[qk] = best
    return out, pd.DataFrame(cos_log, columns=["qk", "adduct", "ik", "cos", "matches"])


def promote(d, smiles, keys, formula, metric):
    """Move-or-insert `smiles` at rank 1; return new truth rank (0 if absent/outside 25)."""
    L = list(d["S"])
    if smiles in L:
        j = L.index(smiles)
        new = [smiles] + [s for i, s in enumerate(L) if i != j]
        # truth key stays the same structure; its new position
        tk = d["keys"][d["t"] - 1] if d["t"] else None
        if tk is None:
            return 0
        truth_smi = next(s for s, k in zip(d["S"], d["keys"]) if k == tk)
        return new.index(truth_smi) + 1
    new = [smiles] + L
    if d["t"] == 0:
        return 0
    return d["t"] + 1


def price(name, base, fires, region, rng, note):
    """fires: qk -> smiles promoted to rank 1 (insert or move)."""
    fmap = {d["qk"]: d for d in base}
    deltas, rows = {}, []
    for qk, smi in fires.items():
        d = fmap[qk]
        t2 = promote(d, smi, d["keys"], d["formula"], d["metric"])
        # cap at 25: MRR@25 only
        dl = rr(t2) - rr(d["t"])
        deltas[qk] = dl
        rows.append(dict(qk=qk, delta=round(dl, 6), truth_rank=d["t"], new_rank=t2,
                         truth_is_hit=bool(d["t"] and d["keys"][d["t"] - 1] == d["_hit_ik"]), half=d["h"]))
    all_d = np.array([deltas.get(d["qk"], 0.0) for d in base], float)
    # control: promote a random structure (always a non-truth) on a random list of the region,
    # preserving per-list truth rank; degenerate-but-fair null for a move-or-insert rule.
    null = []
    for _ in range(DRAWS):
        qk = str(rng.choice([d["qk"] for d in region]))
        d = fmap[qk]
        t2 = d["t"] + 1
        null.append(rr(t2) - rr(d["t"]))
    null = np.asarray(null)
    units = float(all_d.sum())
    return dict(name=name, note=note, region=len(region), fires=len(fires),
                fix=int(sum(x > 1e-12 for x in deltas.values())),
                hurt=int(sum(x < -1e-12 for x in deltas.values())),
                neutral=int(sum(abs(x) <= 1e-12 for x in deltas.values())),
                truth_is_hit=int(sum(r["truth_is_hit"] for r in rows)),
                units=round(units, 6),
                half0=round(float(all_d[[d["h"] == 0 for d in base]].sum()), 6),
                half1=round(float(all_d[[d["h"] == 1 for d in base]].sum()), 6),
                jitter_mean=round(float(null.mean()), 6),
                jitter_p95=round(float(np.quantile(null, 0.95)), 6),
                jitter_p_ge=round(float((np.sum(null >= units - 1e-12) + 1) / (len(null) + 1)), 6),
                fire_rows=rows)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    import n1_leakfree as n1
    c41 = n1.load_c41()
    Q, spectra = n1.load_lists(c41, "san")
    Qn, _ = n1.load_lists(c41, "nnpop")
    libmax, coslog = build_library_max()
    coslog.to_parquet(W / "t13_libnear_cos.parquet", index=False)
    for d in Q + Qn:
        b = libmax.get(d["qk"], dict(cos=0.0, ik="", smiles="", matches=0, n_win=0))
        d["libmax"] = round(float(b["cos"]), 6)
        d["_hit_ik"] = b["ik"]
        d["_hit_smi"] = b["smiles"]
        d["_hit_m"] = int(b["matches"])
        d["near"] = 0.6 <= b["cos"] < 0.825
        d["band"] = ("0.6-0.7" if 0.6 <= b["cos"] < 0.7 else "0.7-0.825" if 0.7 <= b["cos"] < 0.825
                     else ">=0.825" if b["cos"] >= 0.825 else "<0.6")
    vals = np.array([d["libmax"] for d in Q])
    diag = dict(lists=len(Q), halves=dict(fit=sum(d["h"] == 0 for d in Q), test=sum(d["h"] == 1 for d in Q)),
                libmax_quantiles={q: round(float(np.quantile(vals, q)), 4) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
                libmax_zero=int((vals == 0).sum()),
                bands=dict(Counter(d["band"] for d in Q)),
                near_n=sum(d["near"] for d in Q),
                near_with_hit_smiles=sum(1 for d in Q if d["near"] and d["_hit_smi"]),
                near_matches_ge4=sum(1 for d in Q if d["near"] and d["_hit_m"] >= 4),
                near_hit_in_list=sum(1 for d in Q if d["near"] and d["_hit_smi"] in d["S"]),
                near_truth_is_hit=sum(1 for d in Q if d["near"] and d["t"] and d["keys"][d["t"] - 1] == d["_hit_ik"]),
                near_leader_right=sum(1 for d in Q if d["near"] and d["t"] == 1),
                near_truth_rank=dict(Counter(d["t"] for d in Q if d["near"])),
                truth_in_library=sum(1 for d in Q if d["t"] and d["_hit_ik"] == d["keys"][d["t"] - 1]),
                truth_in_library_all=sum(1 for d in Q if d["keys"][d["t"] - 1] in set(coslog.ik) if d["t"]),
                seconds=round(time.time() - t0, 1), draws=DRAWS, seed=SEED)

    near = [d for d in Q if d["near"] and len(d["S"]) >= 2]
    near2 = [d for d in Qn if d["near"] and len(d["S"]) >= 2]
    fires = {d["qk"]: d["_hit_smi"] for d in near if d["_hit_smi"]}
    fires_m4 = {d["qk"]: d["_hit_smi"] for d in near if d["_hit_smi"] and d["_hit_m"] >= 4}
    fires_hi = {d["qk"]: d["_hit_smi"] for d in near if d["_hit_smi"] and d["libmax"] >= 0.7}
    fires_lo = {d["qk"]: d["_hit_smi"] for d in near if d["_hit_smi"] and d["libmax"] < 0.7}
    fires_nn = {d["qk"]: d["_hit_smi"] for d in near2 if d["_hit_smi"]}

    res = [
        price("A1 lib hit -> rank 1, lib 0.6-0.825", Q, fires, near, rng, "primary; sanpier order"),
        price("A2 same + matches>=4", Q, fires_m4, near, rng, "ExtLib-like peak match floor"),
        price("A3 band 0.7-0.825 only", Q, fires_hi, near, rng, "the a1-like confident sub-band"),
        price("A4 band 0.6-0.7 only", Q, fires_lo, near, rng, "the sub-band a1 never reached"),
        price("A1 on nn+pop proxy order", Qn, fires_nn, near2, rng, "sensitivity: production-like order"),
    ]

    # same-formula analogue arm: among list candidates whose formula == hit formula, promote the
    # one with the highest Tanimoto to the hit structure.
    txt = []
    for r in res:
        txt.append({k: r[k] for k in ("name", "region", "fires", "fix", "hurt", "neutral", "truth_is_hit",
                                      "units", "half0", "half1", "jitter_mean", "jitter_p95", "jitter_p_ge")})
    out = dict(diagnostics=diag, results=res)
    (W / "t13_libnear.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf8")
    print(json.dumps(diag, indent=1, default=str))
    for r in txt:
        print(r)
    print()
    print("near-miss fire rows (san):")
    for r in res[0]["fire_rows"]:
        print(r)
    print("wrote", W / "t13_libnear.json", "seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
