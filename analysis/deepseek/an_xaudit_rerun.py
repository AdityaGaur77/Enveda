"""AN-XAUDIT step 3: the leak-free rerun of the an_xmodel e1_ins2 rule.

A. v66-sim{0,1,2} bench (the an_xmodel bench; 348 molecules, ALL train structures):
   - engine-1 own-list (v_rank) MRR by src (np/e180/lib)
   - fired / conditional / e1_ins2 arm delta by src
B. v69-fair{0,1,2} bench (the clean sim; 234 np molecules; engine-1 = FPNet A + newranker_npfree,
   both built with the np identities held out):
   - same diagnostic + the frozen e1_ins2 rule (insert engine-1's rank-1 pick at rank 2 when it
     differs from the shipped rank-1 and is not already there), W/L/T, dMRR@25, paired bootstrap
     95% CI (10,000 resamples, rng(0)), md5-parity halves.

Run: py -3.14 -X utf8 analysis/deepseek/an_xaudit_rerun.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"


def rr(rank):
    return 1.0 / rank if rank > 0 else 0.0


def build(shards, tag):
    """Per-molecule rows from rank_rows.parquet + sim_ranks.csv, an_xmodel_build semantics."""
    truth, ranks = {}, {}
    for k in shards:
        st = pd.read_csv(ROOT / f"work/out_{tag}{k}/sim_truth.csv")
        st["mid"] = st.mid.astype(str)
        for r in st.drop_duplicates("mid").itertuples(index=False):
            truth[r.mid] = (r.smiles, r.src)
        sr = pd.read_csv(ROOT / f"work/out_{tag}{k}/sim_ranks.csv")
        sr["mid"] = sr.mid.astype(str)
        for r in sr.itertuples(index=False):
            ranks[r.mid] = int(r.rank)
    rk = pd.concat([pd.read_parquet(ROOT / f"work/out_{tag}{k}/rank_rows.parquet").assign(shard=k)
                    for k in shards], ignore_index=True)
    rows = []
    for mid, g in rk.groupby("mid"):
        mid = str(mid)
        if mid not in ranks:
            continue
        g = g.copy()
        lst = g[g.sub_rank <= 25].sort_values("sub_rank")
        ship = [str(s) for s in lst.smiles]
        if not ship:
            continue
        flags = [int(v) for v in lst.is_truth]
        tr = ranks[mid]
        v1 = g[g.v_rank == 1]
        pick = None
        if len(v1):
            r0 = v1.iloc[0]
            sub = int(r0.sub_rank) if r0.sub_rank <= 25 else 0
            pick = dict(smiles=str(r0.smiles), sub_rank=sub, is_truth=int(r0.is_truth))
        # engine-1 own list MRR (v_rank order, top 25)
        vl = g[g.v_rank <= 25].sort_values("v_rank")
        vflags = [int(v) for v in vl.is_truth]
        e1_rank = next((i + 1 for i, f in enumerate(vflags) if f), 0)
        rows.append(dict(mid=mid, src=truth[mid][1], ship=ship, truth_flags=flags,
                         truth_rank=tr, pick=pick, e1_rank=e1_rank))
    return rows


def half(mid):
    return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"


def e1_ins2(r):
    """The frozen an_xmodel rule: insert engine-1's pick at rank 2 (ins variant). None = no fire."""
    pick = r["pick"]
    if not pick or pick["smiles"] == r["ship"][0]:
        return None
    try:
        p = r["ship"].index(pick["smiles"]) + 1
    except ValueError:
        p = 0
    if p == 2:
        return None
    out = [s for s in r["ship"] if s != pick["smiles"]]
    out.insert(1, pick["smiles"])
    return out[:25]


def new_rank(r, new):
    if new is None:
        return r["truth_rank"]
    for i, s in enumerate(new, 1):
        if s in r["ship"]:
            j = r["ship"].index(s)
            if r["truth_flags"][j]:
                return i
    return 0


def arm_delta(r):
    new = e1_ins2(r)
    return rr(new_rank(r, new)) - rr(r["truth_rank"])


def ci(d, rng=np.random.default_rng(0)):
    n = len(d)
    if n == 0:
        return (0.0, 0.0)
    idx = rng.integers(0, n, size=(10000, n))
    boots = d[idx].mean(axis=1)
    return tuple(np.percentile(boots, [2.5, 97.5]))


def diag(rows, label):
    n = len(rows)
    ship_mrr = float(np.mean([rr(r["truth_rank"]) for r in rows]))
    e1_mrr = float(np.mean([rr(r["e1_rank"]) for r in rows]))
    e1_top1 = float(np.mean([r["e1_rank"] == 1 for r in rows]))
    dis = [r for r in rows if r["pick"] and r["pick"]["smiles"] != r["ship"][0]]
    cond_pick = (float(np.mean([r["pick"]["is_truth"] for r in dis])) if dis else float("nan"))
    cond_ship = (float(np.mean([r["truth_flags"][0] for r in dis])) if dis else float("nan"))
    fired = [r for r in rows if e1_ins2(r) is not None]
    d = np.asarray([arm_delta(r) for r in rows])
    wins = int((d > 1e-12).sum())
    losses = int((d < -1e-12).sum())
    lo, hi = ci(d)
    t2 = [r for r in dis if r["truth_flags"][1] if len(r["truth_flags"]) > 1]
    return dict(label=label, n=n, ship_mrr=round(ship_mrr, 5), e1_mrr=round(e1_mrr, 5),
                e1_top1=round(e1_top1, 4), disagree=len(dis),
                p_pick_truth=round(cond_pick, 4), p_ship_truth=round(cond_ship, 4),
                fired=len(fired), wins=wins, losses=losses,
                delta=round(float(d.mean()), 5), lo=round(lo, 5), hi=round(hi, 5),
                truth_at2_today=len(t2))


def main():
    out = {}

    # ---- A. the an_xmodel v66 bench, by src ----
    v66 = build([0, 1, 2], "v66-sim")
    print(f"v66 bench n={len(v66)}")
    for src in ("np", "e180", "lib", "ALL"):
        rows = v66 if src == "ALL" else [r for r in v66 if r["src"] == src]
        d = diag(rows, f"v66/{src}")
        print(json.dumps(d))
        out[f"v66_{src}"] = d

    # ---- B. the clean sim v69-fair ----
    fair = build([0, 1, 2], "v69-fair")
    print(f"\nv69-fair bench n={len(fair)}  srcs {pd.Series([r['src'] for r in fair]).value_counts().to_dict()}")
    d = diag(fair, "fair/ALL")
    print(json.dumps(d))
    out["fair_ALL"] = d
    for h in ("fit", "test"):
        rows = [r for r in fair if half(r["mid"]) == h]
        dh = diag(rows, f"fair/{h}")
        print(json.dumps(dh))
        out[f"fair_{h}"] = dh

    # ---- fired-row anatomy on the fair bench ----
    print("\nfair fired rows:")
    for r in fair:
        if e1_ins2(r) is not None:
            new = e1_ins2(r)
            dd = rr(new_rank(r, new)) - rr(r["truth_rank"])
            try:
                p = r["ship"].index(r["pick"]["smiles"]) + 1
            except ValueError:
                p = 0
            print(f"  {r['mid']} {r['src']} pick@{p} pick=truth={r['pick']['is_truth']} "
                  f"truth {r['truth_rank']}->{new_rank(r, new)} d={dd:+.4f}")

    # ---- what today's rank 2 is on fired fair rows (reverse risk) ----
    fired_rows = [r for r in fair if e1_ins2(r) is not None]
    t2 = sum(1 for r in fired_rows if len(r["truth_flags"]) > 1 and r["truth_flags"][1])
    print(f"fired rows where today's rank 2 is the truth: {t2}/{len(fired_rows)}")

    # ---- cross-check: same rule on the v66 bench, np-only vs fair ----
    print("\nv66 np-only (engine-1 models that DID see np via full1/pool-fp/ranker):")
    rows = [r for r in v66 if r["src"] == "np"]
    print(json.dumps(diag(rows, "v66/np")))

    # ---- controlled intersection: np molecules present in BOTH v66 and fair shards ----
    # same truths, same FPNet A bank, same pool/library hiding; only the ranker differs
    # (v66: public ranker_v4b, trained by the author on his own sims -> memorised per the v66
    #  conclusion; fair: newranker_npfree, built with every np identity held out).
    v66np = {r["mid"]: r for r in v66 if r["src"] == "np"}
    fairnp = {r["mid"]: r for r in fair if r["src"] == "np"}
    inter = sorted(set(v66np) & set(fairnp))
    print(f"\ncontrolled intersection (same np molecules in v66 and fair): n={len(inter)}")
    a = diag([v66np[m] for m in inter], "inter/v66-ranker")
    b = diag([fairnp[m] for m in inter], "inter/fair-ranker")
    print(json.dumps(a))
    print(json.dumps(b))
    out["intersection_v66ranker"] = a
    out["intersection_fairranker"] = b

    (W / "an_xaudit_rerun.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("\nsaved", W / "an_xaudit_rerun.json")


if __name__ == "__main__":
    main()
