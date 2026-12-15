"""T13_ARMC: price the arm-c *move shape* on the r5 clean bench.

Arm c (kaggle/p531wcap cell 41) is an audit arm: it lists molecules whose rank 1 the
VT x analog agreement merge changed and that change survived to the final list. Enabling it
as a firing arm means: put the pre-merge leader back at rank 1 (the promoted candidate goes to
rank 2). That population is not observable on r5 (no VT lists, no analog candidates: 0/116 keys).

What IS observable on r5: lists whose final rank 1 is not the neural fusion's own favourite
among the same 25 candidates. On those the arm-c move is exactly "demote the outside-signal
leader, promote the neural favourite". We price that move, with halves and a matched
random-move control, on both the san and the nnpop proxy lists (n1 convention).
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import n1_leakfree as n1

W = n1.W
DRAWS = 2000
SEED = 1213


def half(qk):
    return n1.half(qk)


def build(mode, c41):
    """One record per r5 list: final order (mode), truth rank, and the alternative order's leader."""
    clean_df = pd.read_parquet(W / "r5_clean150.parquet")
    clean = set(clean_df.key.astype(str))
    truth = dict(zip(clean_df.key.astype(str), clean_df.truth_skey.astype(str)))
    rows = {str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_300.pkl")["rows"] if str(r["qk"]) in clean}
    rows.update({str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_1000.pkl")["rows"] if str(r["qk"]) in clean})
    pop_df = pd.read_parquet(W / "r5_pool_cands2_all.parquet", columns=["qk", "skey", "pop"])
    pop_df = pop_df[pop_df.qk.astype(str).isin(clean)]
    pop = {(str(a), str(b)): float(c) for a, b, c in zip(pop_df.qk, pop_df.skey, pop_df["pop"])}
    formula, metric_key = c41["_c2_chem"]()
    out = []
    for qk in sorted(rows):
        r = rows[qk]
        if len(r["keys"]) < 2:
            continue
        nn = sum(n1.LAM[m] * n1.z(r[m]) for m in n1.MODELS)
        pv = np.array([pop.get((qk, str(k)), np.nan) for k in r["keys"]], float)
        pv = np.where(np.isfinite(pv), pv, np.nanmin(pv) if np.isfinite(pv).any() else 0.0)
        nnpop = nn + 0.25 * n1.z(pv)
        san = n1.z(r["san"])
        base = {"san": san, "nnpop": nnpop, "nnonly": nn}[mode]
        other = {"san": nnpop, "nnpop": san}[mode]
        order = np.argsort(-base, kind="stable")[:25]
        keys = [str(r["keys"][i]) for i in order]
        smis = [str(r["smiles"][i]) for i in order]
        t = keys.index(truth[qk]) + 1 if truth[qk] in keys else 0
        alt_i = int(np.argmax([other[i] for i in order]))
        met = [metric_key(s) for s in smis]
        d = dict(qk=qk, h=half(qk), keys=keys, S=smis, met=met, t=t, alt=alt_i,
                 alt_is_truth=(t == alt_i + 1), lead_is_truth=(t == 1),
                 same_key=(met[alt_i] == met[0]), n=len(order))
        out.append(d)
    return out


def move(d, k):
    """Arm-c swap: S[k] to rank 1, S[0] to rank 2, the rest in order (exactly _c2_swap)."""
    L = d["S"]
    lead, chal = L[0], L[k]
    return [chal, lead] + [s for s in L[1:] if s != chal]


def delta(d, k):
    if d["t"] == 0:
        return 0.0
    L1 = move(d, k)
    smi = d["S"][d["t"] - 1]
    t1 = L1.index(smi) + 1
    rr = lambda t: (1.0 / t) if 1 <= t <= 25 else 0.0
    return rr(t1) - rr(d["t"])


def jitter(rng, region, ks):
    """Same-shape moves on random lists (rank k -> 1, rank 1 -> 2)."""
    by = {d["qk"]: d for d in region}
    avail = set(by)
    tot = 0.0
    for k in sorted(ks, reverse=True):
        cand = [q for q in sorted(avail) if by[q]["n"] > k]
        if not cand:
            return None
        qk = str(rng.choice(cand))
        tot += delta(by[qk], k)
        avail.discard(qk)
    return tot


def price(name, Q, fires, region, rng):
    fmap = {d["qk"]: d for d in Q}
    deltas = {qk: delta(fmap[qk], k) for qk, k in fires.items()}
    all_d = np.array([deltas.get(d["qk"], 0.0) for d in Q], float)
    ks = list(fires.values())
    null = []
    for _ in range(DRAWS):
        j = jitter(rng, region, ks)
        if j is None:
            raise RuntimeError("jitter infeasible")
        null.append(j)
    null = np.asarray(null)
    units = float(all_d.sum())
    return dict(name=name, region=len(region), fires=len(fires),
                fix=int(sum(x > 1e-12 for x in deltas.values())),
                hurt=int(sum(x < -1e-12 for x in deltas.values())),
                neutral=int(sum(abs(x) <= 1e-12 for x in deltas.values())),
                units=round(units, 6),
                half0=round(float(all_d[[d["h"] == 0 for d in Q]].sum()), 6),
                half1=round(float(all_d[[d["h"] == 1 for d in Q]].sum()), 6),
                jitter_mean=round(float(null.mean()), 6),
                jitter_p95=round(float(np.quantile(null, 0.95)), 6),
                jitter_p_ge=round(float((np.sum(null >= units - 1e-12) + 1) / (len(null) + 1)), 6),
                draws=DRAWS, move_ranks={str(k): ks.count(k) for k in sorted(set(ks))},
                rows=[dict(qk=qk, k=int(k), delta=round(float(deltas[qk]), 6),
                           truth_rank=fmap[qk]["t"], alt_is_truth=fmap[qk]["alt_is_truth"],
                           half=fmap[qk]["h"]) for qk, k in sorted(fires.items())])


def main():
    rng = np.random.default_rng(SEED)
    c41 = n1.load_c41()
    out = {}
    for mode in ("san", "nnpop"):
        Q = build(mode, c41)
        dis = [d for d in Q if d["alt"] != 0 and not d["same_key"] and d["n"] > d["alt"]]
        fires = {d["qk"]: d["alt"] for d in dis}
        region = [d for d in Q if d["n"] > 1]
        # arm c: no ranking key -> cap 25 in submission order. Show both uncapped and cap-25.
        cap = {qk: k for i, (qk, k) in enumerate(fires.items()) if i < 25}
        out[mode] = dict(
            lists=len(Q), disagree=len(dis),
            lead_acc=round(float(np.mean([d["lead_is_truth"] for d in Q])), 4),
            alt_acc=round(float(np.mean([d["alt_is_truth"] for d in Q])), 4),
            dis_lead_acc=round(float(np.mean([d["lead_is_truth"] for d in dis])), 4) if dis else None,
            dis_alt_acc=round(float(np.mean([d["alt_is_truth"] for d in dis])), 4) if dis else None,
            dis_k_hist={str(k): sum(1 for d in dis if d["alt"] == k) for k in sorted({d["alt"] for d in dis})},
            armc_all=price(f"arm-c move, all disagreeing lists ({mode} lists)", Q, fires, region, rng),
            armc_cap=price(f"arm-c move, cap 25 ({mode} lists)", Q, cap, region, rng),
        )
        print(mode, {k: v for k, v in out[mode].items() if not k.startswith("armc")})
    (W / "t13a_price.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf8")
    print("wrote", W / "t13a_price.json")


if __name__ == "__main__":
    main()
