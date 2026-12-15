"""T13_BLIND: is there a better ORDER for the ICE-blind (cell-41 arm-a) lists?

Base: kaggle/p531wcap. Its cell 41 is byte-identical to p531r2b inside `_c2_neural`:
arm a picks, per ICE-blind list, the same-formula same-gate challenger with the largest
agreed margin min_k(z_k(c)-z_k(lead)) (tie-break: fused margin, list index), then takes
the first C2_CAP=15 lists under the same ordering `(-metric, -second, mid)`.

Leak-free universe: the 116 r5 clean lists (work/r5_clean150.parquet x
research/r1213/ft/hold_keys.txt), md5 halves, n1_leakfree.price control (2,000
random-list draws with the actual challenger-rank mix).

ICE-blind is taken exactly where the cached ICEBERG/GLACIER outputs allow it:
work/brsig_ice_out.json + work/brsig_gl_out.json hold `ice_ex_mean`/GL per
(molecule, candidate), None = no covered spectrum. A list is blind when no candidate
of its final top 25 has a non-None ICE or GL score AND its top 25 is a subset of the
ICE input candidate set (work/brsig_ice_in_r5.json; cands = the 4-scorer fusion top 25
of the depth-300 prefix). The [M+H]+-absent proxy of n1_leakfree is priced alongside.

Writes only analysis/deepseek/work/t13b_price.json.
"""
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import n1_leakfree as n  # noqa: E402

MODELS = n.MODELS
LAMS_A = (0.48, 0.22, 0.16, 0.14)
BAD = frozenset(("", "C", "CC", "CCC"))
CAND_ORDERS = ("agreed", "fused", "cpv11", "rank", "pop", "fusedpop")
LIST_ORDERS = ("agreed", "fused", "n_agree", "rank", "pop", "zlead")
ICE = json.loads((W / "brsig_ice_out.json").read_text(encoding="utf8"))
GL = json.loads((W / "brsig_gl_out.json").read_text(encoding="utf8"))
INP = {str(m["mid"]): set(m["cands"]) for m in
       json.loads((W / "brsig_ice_in_r5.json").read_text(encoding="utf8"))}


def blind_status(qk, S):
    di, dg = ICE.get(qk) or {}, GL.get(qk) or {}
    scored = any(di.get(s) is not None for s in S) or any(dg.get(s) is not None for s in S)
    subset = set(S) <= INP.get(qk, set())
    return (not scored) and subset, (not scored), subset


def cand_table(c41, d):
    L, raw = d["S"], d["raw"]
    if len(L) < 2 or L[0] in BAD:
        return [], {}
    lead, fl = L[0], d["formula"][0]
    Z = {m: c41["_c2_z"](L, raw[m]) for m in MODELS}
    rl = {m: raw[m].get(lead, np.nan) for m in MODELS}
    kl = d["metric"][0]
    zlead = float(sum(l * Z[m][lead] for l, m in zip(LAMS_A, MODELS))) if all(
        np.isfinite(Z[m][lead]) for m in MODELS) else np.nan
    info = dict(zlead=zlead)
    if kl is None or not all(np.isfinite(x) for x in rl.values()):
        return [], info
    out = []
    for j in range(1, len(L)):
        c = L[j]
        if c in BAD or not fl or d["formula"][j] != fl or d["metric"][j] == kl:
            continue
        rc = {m: raw[m].get(c, np.nan) for m in MODELS}
        if not all(np.isfinite(x) for x in rc.values()) or not all(rc[m] > rl[m] for m in MODELS):
            continue
        dif = {m: Z[m][c] - Z[m][lead] for m in MODELS}
        agreed = min(dif.values())
        fused = sum(l * dif[m] for l, m in zip(LAMS_A, MODELS))
        cpv11 = min(dif["cp"], dif["v11"])
        zpd = float(d["zpop"][j] - d["zpop"][0])
        if not (np.isfinite(agreed) and np.isfinite(fused)):
            continue
        out.append(dict(rank=j + 1, smi=c, agreed=float(agreed), fused=float(fused), cpv11=float(cpv11),
                        pop=float(agreed) + 0.25 * zpd, fusedpop=float(fused) + 0.25 * zpd,
                        zpd=zpd, dif=dif))
    return out, info


def pick_one(cands, order):
    rank_of = {c["smi"]: c["rank"] for c in cands}
    return sorted(cands, key=lambda x: (-x[order], -x["agreed"], rank_of[x["smi"]]))[0]


def fires_rule(rows, cand_order="agreed", list_order="agreed", cap=15):
    sel = []
    for d, cands, info in rows:
        if not cands:
            continue
        p = pick_one(cands, cand_order)
        key = {"agreed": p["agreed"], "fused": p["fused"], "rank": -p["rank"],
               "n_agree": len(cands), "pop": p["pop"],
               "zlead": -info["zlead"] if np.isfinite(info["zlead"]) else -1e9}[list_order]
        sel.append((key, -p["rank"], d["qk"], p))
    sel.sort(key=lambda t: (-t[0], t[1], t[2]))
    sel = sel[:cap]
    return {qk: p["rank"] for _, _, qk, p in sel}, [qk for _, _, qk, _ in sel]


def oracle_fires(rows, cap=15):
    out = {}
    for d, cands, _ in rows:
        truth = d["keys"][d["t"] - 1] if d["t"] else None
        if truth is None:
            continue
        for c in cands:
            if d["metric"][c["rank"] - 1] == truth:
                out[d["qk"]] = c["rank"]
                break
    return dict(list(out.items())[:cap])


def main():
    t0 = time.time()
    rng = np.random.default_rng(n.SEED + 2)
    c41 = n.load_c41()
    res = {}
    for mode in ("nnonly", "nnpop", "san"):
        Q = pickle.load(open(W / f"t13b_Q_{mode}.pkl", "rb"))
        rows = []
        for d in Q:
            c, info = cand_table(c41, d)
            rows.append((d, c, info))
        regions = {
            "exact": {d["qk"]: (lambda s: s[0])(blind_status(d["qk"], d["S"])) for d in Q},
            "exact_any": {d["qk"]: blind_status(d["qk"], d["S"])[1] for d in Q},
            "molblind": {d["qk"]: not any((ICE.get(d["qk"]) or {}).get(s) is not None
                                          or (GL.get(d["qk"]) or {}).get(s) is not None
                                          for s in INP.get(d["qk"], [])) for d in Q},
            "mhproxy": {d["qk"]: not d["has_mh"] for d in Q},
        }
        block = {}
        for rname, flags in regions.items():
            rset = {q for q, v in flags.items() if v}
            region = [d for d in Q if d["qk"] in rset]
            sub = [(d, c, i) for d, c, i in rows if d["qk"] in rset]
            elig = [(d, c, i) for d, c, i in sub if c]
            block[rname] = dict(
                lists=len(region), eligible=len(elig),
                multi=[d["qk"] for d, c, i in elig if len(c) > 1],
                cand_counts=dict(Counter(len(c) for d, c, i in elig)),
                truth1=[d["qk"] for d, c, i in elig if d["t"] == 1],
                truth_any=[d["qk"] for d, c, i in elig if d["t"] > 0],
                subset_fail=int(sum(1 for d in Q if not blind_status(d["qk"], d["S"])[2])),
            )
            arms = {}
            combos = [(co, co if co in LIST_ORDERS else "agreed") for co in CAND_ORDERS]
            combos.append(("agreed", "zlead"))
            for co, lo in combos:
                fires, fired = fires_rule(sub, co, lo)
                r = n.price(f"{mode}:{rname}:cand={co}:list={lo}", Q, fires, region, rng,
                            f"r5 proxy {mode}; arm-a gate; blind={rname}")
                r["fired_lists"] = fired
                arms[f"{co}|{lo}"] = r
            arms["none"] = n.price(f"{mode}:{rname}:no-arm-a", Q, {}, region, rng, "reference: nothing fires")
            arms["oracle"] = n.price(f"{mode}:{rname}:oracle", Q, oracle_fires(sub), region, rng,
                                     "ceiling: gate candidate that is the truth")
            block[rname]["arms"] = arms
            base_fires, base_lists = fires_rule(sub, "agreed", "agreed")
            lev = {}
            for co, lo in combos:
                f, lst = fires_rule(sub, co, lo)
                lev[f"{co}|{lo}"] = dict(same_fires=int(f == base_fires), same_lists=int(lst == base_lists),
                                         diff_lists=[[q, base_fires.get(q), f.get(q)] for q in
                                                     sorted(set(base_fires) | set(f)) if base_fires.get(q) != f.get(q)])
            block[rname]["leverage"] = lev
        res[mode] = block
    out = dict(meta=dict(seconds=round(time.time() - t0, 1), draws=n.DRAWS, seed=n.SEED + 2,
                         models=MODELS, lams=LAMS_A, cap=15,
                         ice_blind_rule="no non-None ICEBERG/GLACIER score on the final top 25 and top25 in ICE input cands"),
               modes=res)
    (W / "t13b_price.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf8")

    for mode, block in res.items():
        print(f"\n===== {mode}")
        for rname in ("exact", "exact_any", "molblind", "mhproxy"):
            b = block[rname]
            print(f"-- {rname}: lists {b['lists']} eligible {b['eligible']} multi {len(b['multi'])} "
                  f"truth@1 {len(b['truth1'])} present {len(b['truth_any'])} cands {b['cand_counts']} "
                  f"subset_fail {b['subset_fail']}")
            for name, r in b["arms"].items():
                print(f"   {name:20s} fires {r['fires']:3d} {r['fix']}/{r['hurt']}/{r['neutral']} "
                      f"units {r['units']:+.2f} halves {r['half0']:+.2f}/{r['half1']:+.2f} "
                      f"jit {r['jitter_p95']:+.2f} p {r['jitter_p_ge']:.3f} ranks {r['move_ranks']}")
            print("   fired:", [(x["qk"], x["rank"], x["delta"], x["truth_rank"]) for x in b["arms"]["agreed|agreed"]["fire_rows"]])
            print("   leverage:", {k: (v["same_fires"], v["same_lists"], v["diff_lists"]) for k, v in b["leverage"].items()})
    print("\nwrote", W / "t13b_price.json", "seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
