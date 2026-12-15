"""T13_LIBNEAR part 2: reuse the cosine log, fix the null (t=0 must stay 0), add the
same-formula-analogue arm and the band diagnostics."""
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

DRAWS = 2000
SEED = 1211


def rr(t):
    return 1.0 / t if 1 <= t <= 25 else 0.0


def new_rank(d, smiles):
    """rank the truth takes after promoting `smiles` to rank 1 (insert or move)."""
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


def price(name, base, fires, region, rng, note):
    fmap = {d["qk"]: d for d in base}
    rows = []
    for qk, smi in fires.items():
        d = fmap[qk]
        t2 = new_rank(d, smi)
        rows.append(dict(qk=qk, delta=round(rr(t2) - rr(d["t"]), 6), truth_rank=d["t"], new_rank=t2,
                         truth_is_hit=bool(d["t"] and d["keys"][d["t"] - 1] == d["_hit_ik"]),
                         hit_in_list=bool(smi in d["S"]), half=d["h"], libmax=d["libmax"]))
    deltas = {r["qk"]: r["delta"] for r in rows}
    all_d = np.array([deltas.get(d["qk"], 0.0) for d in base], float)
    units = float(all_d.sum())
    null = []
    pool = [d for d in region]
    for _ in range(DRAWS):
        d = pool[int(rng.integers(len(pool)))]
        t2 = d["t"] + 1 if d["t"] else 0
        null.append(rr(t2) - rr(d["t"]))
    null = np.asarray(null)
    return dict(name=name, note=note, region=len(region), fires=len(fires),
                fix=int(sum(x > 1e-12 for x in deltas.values())),
                hurt=int(sum(x < -1e-12 for x in deltas.values())),
                neutral=int(sum(abs(x) <= 1e-12 for x in deltas.values())),
                truth_is_hit=int(sum(r["truth_is_hit"] for r in rows)),
                hit_in_list=int(sum(r["hit_in_list"] for r in rows)),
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
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")

    c41 = n1.load_c41()
    formula, metric_key = c41["_c2_chem"]()
    Q, _ = n1.load_lists(c41, "san")
    Qn, _ = n1.load_lists(c41, "nnpop")

    cos = pd.read_parquet(W / "t13_libnear_cos.parquet")
    agg = cos.sort_values("cos", ascending=False).drop_duplicates("qk").set_index("qk")
    st = pd.read_parquet(W / "anlib/train_full_struct.parquet")
    smi_of = dict(zip(st.ik.astype(str), st.smiles.astype(str)))

    for d in Q + Qn:
        a = agg.loc[d["qk"]] if d["qk"] in agg.index else None
        d["libmax"] = round(float(a["cos"]), 6) if a is not None else 0.0
        d["_hit_ik"] = str(a["ik"]) if a is not None else ""
        d["_hit_m"] = int(a["matches"]) if a is not None else 0
        d["_hit_smi"] = smi_of.get(d["_hit_ik"], "") if a is not None else ""
        d["near"] = 0.6 <= d["libmax"] < 0.825
        d["band"] = ("0.6-0.7" if 0.6 <= d["libmax"] < 0.7 else "0.7-0.825" if 0.7 <= d["libmax"] < 0.825
                     else ">=0.825" if d["libmax"] >= 0.825 else "<0.6")

    # ---- diagnostics by band
    def diag_band(name):
        sub = [d for d in Q if d["band"] == name]
        return dict(n=len(sub), truth_rank=dict(Counter(d["t"] for d in sub)),
                    leader_right=sum(d["t"] == 1 for d in sub),
                    truth_present=sum(d["t"] > 0 for d in sub),
                    hit_is_truth=sum(1 for d in sub if d["t"] and d["keys"][d["t"] - 1] == d["_hit_ik"]),
                    hit_eq_truth_or_analog=0)
    diag = dict(lists=len(Q), bands={b: diag_band(b) for b in ("<0.6", "0.6-0.7", "0.7-0.825", ">=0.825")},
                near=dict(hit_in_list=sum(1 for d in Q if d["near"] and d["_hit_smi"] in d["S"]),
                          hit_matches_ge4=sum(1 for d in Q if d["near"] and d["_hit_m"] >= 4),
                          truth_absent=sum(1 for d in Q if d["near"] and d["t"] == 0)),
                seconds=round(time.time() - t0, 1))

    # ---- same-formula analogue arm
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fp_cache = {}

    def fp(s):
        if s not in fp_cache:
            m = Chem.MolFromSmiles(s)
            fp_cache[s] = gen.GetFingerprint(m) if m is not None else None
        return fp_cache[s]

    def pick_analogue(d):
        """among list candidates with the hit's formula, the one with max Tanimoto to the hit."""
        hs, hk = d["_hit_smi"], d["_hit_ik"]
        if not hs or d["t"] == 0 and not d["S"]:
            return None, {}
        hf = formula(hs)
        fh = fp(hs)
        if fh is None:
            return None, {}
        best, bestt = None, -1.0
        for s, f in zip(d["S"], d["formula"]):
            if f != hf:
                continue
            fs = fp(s)
            if fs is None:
                continue
            t = float(DataStructs.TanimotoSimilarity(fh, fs))
            if t > bestt:
                best, bestt = s, t
        return best, dict(formula=hf, tan=bestt)

    near = [d for d in Q if d["near"] and len(d["S"]) >= 2]
    near2 = [d for d in Qn if d["near"] and len(d["S"]) >= 2]
    fires_a1 = {d["qk"]: d["_hit_smi"] for d in near if d["_hit_smi"]}
    fires_a2 = {d["qk"]: d["_hit_smi"] for d in near if d["_hit_smi"] and d["_hit_m"] >= 4}
    fires_hi = {d["qk"]: d["_hit_smi"] for d in near if d["_hit_smi"] and d["libmax"] >= 0.7}
    fires_lo = {d["qk"]: d["_hit_smi"] for d in near if d["_hit_smi"] and d["libmax"] < 0.7}
    fires_nn = {d["qk"]: d["_hit_smi"] for d in near2 if d["_hit_smi"]}
    # any library hit, whole weak region (lib < 0.825) -- the a1 kill test
    weakband = [d for d in Q if d["libmax"] < 0.825 and len(d["S"]) >= 2]
    fires_weak = {d["qk"]: d["_hit_smi"] for d in weakband if d["_hit_smi"]}

    sf_rows, sf_fires = [], {}
    for d in near:
        s, info = pick_analogue(d)
        if s is None:
            sf_rows.append(dict(qk=d["qk"], fired=False, **info))
            continue
        sf_fires[d["qk"]] = s
        sf_rows.append(dict(qk=d["qk"], fired=True, truth_rank=d["t"],
                            truth_formula=formula(d["keys"][d["t"] - 1]) if d["t"] else "",
                            candidate_is_truth=bool(d["t"] and d["keys"][d["t"] - 1] ==
                                                    next((k for k2, k in zip(d["S"], d["keys"]) if k2 == s), "")),
                            **info))

    res = [
        price("A1 library hit -> rank 1 (lib 0.6-0.825)", Q, fires_a1, near, rng, "primary; sanpier order"),
        price("A2 A1 + >=4 matched peaks", Q, fires_a2, near, rng, "ExtLib-like peak floor"),
        price("A3 sub-band 0.7-0.825", Q, fires_hi, near, rng, "a1-like confident sub-band"),
        price("A4 sub-band 0.6-0.7", Q, fires_lo, near, rng, "sub-band a1 never reached"),
        price("A5 any library hit, whole weak region (<0.825)", Q, fires_weak, weakband, rng, "a1 shape"),
        price("A1 on nn+pop proxy order", Qn, fires_nn, near2, rng, "sensitivity: production-like order"),
        price("B1 same-formula analogue of the hit -> rank 1", Q, sf_fires, near, rng, "T12 parenthetical"),
    ]
    out = dict(diagnostics=diag, results=res, same_formula=sf_rows)
    (W / "t13_libnear2.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf8")
    print(json.dumps(diag, indent=1, default=str))
    print()
    for r in res:
        print({k: r[k] for k in ("name", "fires", "fix", "hurt", "neutral", "truth_is_hit", "hit_in_list",
                                  "units", "half0", "half1", "jitter_mean", "jitter_p95", "jitter_p_ge")})
    print()
    print("same-formula analogue rows:")
    for r in sf_rows:
        print(r)
    print()
    print("A1 fire rows:")
    for r in res[0]["fire_rows"]:
        print(r)
    print("wrote", W / "t13_libnear2.json", "seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
