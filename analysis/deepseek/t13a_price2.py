"""T13_ARMC corrected proxy: revert an OUTSIDE-signal rank-1 promotion to the neural-only leader.

Arm c's condition in production: the VT x analog agreement merge promoted a candidate to rank 1
on a list where the pre-merge leader led, both under different metric keys, and the promotion
survived to the final list. Arm c's action (as intended) = put the pre-merge leader back at rank 1.

r5 has no VT lists and no analog candidates (0/116 keys), so the merge itself is unobservable.
The nearest r5 stand-in for "outside signal moved rank 1" is the pool-popularity channel
(n1 nnpop = neural z-sum + 0.25*z(pop)) speaking over the neural-only fusion: on lists where the
pop channel changes rank 1 versus the neural-only order, the arm-c analogue is exactly
'demote the pop-promoted leader, promote the neural-only leader'.

Price with halves, a matched same-shape jitter control, and a top-10-by-margin cap (a1's
factory of 10 lists) plus the 25 cap that cell 41 uses.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import n1_leakfree as n1

W = n1.W
DRAWS = 500
SEED = 1213


def build(c41):
    clean_df = pd.read_parquet(W / "r5_clean150.parquet")
    clean = set(clean_df.key.astype(str))
    truth = dict(zip(clean_df.key.astype(str), clean_df.truth_skey.astype(str)))
    rows = {str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_300.pkl")["rows"] if str(r["qk"]) in clean}
    rows.update({str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_1000.pkl")["rows"] if str(r["qk"]) in clean})
    pop_df = pd.read_parquet(W / "r5_pool_cands2_all.parquet", columns=["qk", "skey", "pop"])
    pop_df = pop_df[pop_df.qk.astype(str).isin(clean)]
    pop = {(str(a), str(b)): float(c) for a, b, c in zip(pop_df.qk, pop_df.skey, pop_df["pop"])}
    _, metric_key = c41["_c2_chem"]()
    out = []
    for qk in sorted(rows):
        r = rows[qk]
        if len(r["keys"]) < 2:
            continue
        nn = sum(n1.LAM[m] * n1.z(r[m]) for m in n1.MODELS)
        pv = np.array([pop.get((qk, str(k)), np.nan) for k in r["keys"]], float)
        pv = np.where(np.isfinite(pv), pv, np.nanmin(pv) if np.isfinite(pv).any() else 0.0)
        nnpop = nn + 0.25 * n1.z(pv)
        # production-like order = outside channel on top of the neural fusion
        order = np.argsort(-nnpop, kind="stable")[:25]
        keys = [str(r["keys"][i]) for i in order]
        smis = [str(r["smiles"][i]) for i in order]
        t = keys.index(truth[qk]) + 1 if truth[qk] in keys else 0
        scores = np.array([nnpop[i] for i in order], float)
        alt_i = int(np.argmax([nn[i] for i in order]))
        met = [metric_key(s) for s in smis]
        out.append(dict(qk=qk, h=n1.half(qk), keys=keys, S=smis, met=met, t=t, alt=alt_i,
                        alt_is_truth=(t == alt_i + 1), lead_is_truth=(t == 1),
                        same_key=(met[alt_i] == met[0]), n=len(order),
                        gap=float(scores[0] - scores[alt_i])))
    return out


def move(d, k):
    L = d["S"]
    lead, chal = L[0], L[k]
    return [chal, lead] + [s for s in L[1:] if s != chal]


def delta(d, k):
    if d["t"] == 0:
        return 0.0
    L1 = move(d, k)
    t1 = L1.index(d["S"][d["t"] - 1]) + 1
    rr = lambda t: (1.0 / t) if 1 <= t <= 25 else 0.0
    return rr(t1) - rr(d["t"])


def jitter(rng, region, ks):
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


def price(name, Q, fires, rng):
    fmap = {d["qk"]: d for d in Q}
    deltas = {qk: delta(fmap[qk], k) for qk, k in fires.items()}
    all_d = np.array([deltas.get(d["qk"], 0.0) for d in Q], float)
    region = [d for d in Q if d["n"] > 1]
    ks = list(fires.values())
    null = []
    for _ in range(DRAWS):
        j = jitter(rng, region, ks)
        if j is None:
            raise RuntimeError("infeasible")
        null.append(j)
    null = np.asarray(null)
    units = float(all_d.sum())
    return dict(name=name, region=len(region), fires=len(fires),
                fix=int(sum(x > 1e-12 for x in deltas.values())),
                hurt=int(sum(x < -1e-12 for x in deltas.values())),
                units=round(units, 6),
                half0=round(float(all_d[[d["h"] == 0 for d in Q]].sum()), 6),
                half1=round(float(all_d[[d["h"] == 1 for d in Q]].sum()), 6),
                jitter_mean=round(float(null.mean()), 6),
                jitter_p95=round(float(np.quantile(null, 0.95)), 6),
                p_ge=round(float((np.sum(null >= units - 1e-12) + 1) / (len(null) + 1)), 4),
                move_ranks={str(k): ks.count(k) for k in sorted(set(ks))},
                rows=[dict(qk=qk, k=int(k), delta=round(float(deltas[qk]), 6),
                           truth_rank=fmap[qk]["t"], alt_is_truth=fmap[qk]["alt_is_truth"],
                           gap=round(fmap[qk]["gap"], 3), half=fmap[qk]["h"])
                      for qk, k in sorted(fires.items())])


def main():
    rng = np.random.default_rng(SEED)
    c41 = n1.load_c41()
    Q = build(c41)
    dis = [d for d in Q if d["alt"] != 0 and not d["same_key"] and d["n"] > d["alt"]]
    fires = {d["qk"]: d["alt"] for d in dis}
    by_cap = lambda n: {qk: k for i, (qk, k) in enumerate(sorted(fires.items())[:n])}
    # top-10 by pop-over-neural margin, a1-style confidence ranking
    top10 = dict(sorted(((d["qk"], d["alt"]) for d in dis), key=lambda x: -next(
        d["gap"] for d in dis if d["qk"] == x[0]))[:10])
    out = dict(
        lists=len(Q), disagree=len(dis),
        lead_acc=round(float(np.mean([d["lead_is_truth"] for d in Q])), 4),
        alt_acc=round(float(np.mean([d["alt_is_truth"] for d in Q])), 4),
        dis_lead_acc=round(float(np.mean([d["lead_is_truth"] for d in dis])), 4),
        dis_alt_acc=round(float(np.mean([d["alt_is_truth"] for d in dis])), 4),
        dis_k_hist={str(k): sum(1 for d in dis if d["alt"] == k) for k in sorted({d["alt"] for d in dis})},
        all_dis=price("revert to neural-only leader, all disagreeing lists", Q, fires, rng),
        cap25=price("same, cap 25 (cell-41 C2_CAP for c)", Q, by_cap(25), rng),
        cap10=price("same, top-10 by margin (a1 factory)", Q, top10, rng),
    )
    (W / "t13a_price2.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf8")
    print(json.dumps({k: v for k, v in out.items() if not isinstance(v, dict) or "units" not in v}, indent=1))
    for k in ("all_dis", "cap25", "cap10"):
        v = out[k]
        print(k, {x: v[x] for x in ("fires", "fix", "hurt", "units", "half0", "half1",
                                    "jitter_mean", "jitter_p95", "p_ge")})


if __name__ == "__main__":
    main()
