"""T13 part 3: correct nulls (sum over n_fires), order diagnostics, oracle ceiling, break-even,
and the production-side reach of the 0.6-0.825 band from the frozen evidence parquet."""
import json
import sys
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


def main():
    rng = np.random.default_rng(SEED)
    import n1_leakfree as n1
    c41 = n1.load_c41()
    Q, _ = n1.load_lists(c41, "san")
    Qn, _ = n1.load_lists(c41, "nnpop")
    cos = pd.read_parquet(W / "t13_libnear_cos.parquet")
    agg = cos.sort_values("cos", ascending=False).drop_duplicates("qk").set_index("qk")
    st = pd.read_parquet(W / "anlib/train_full_struct.parquet")
    smi_of = dict(zip(st.ik.astype(str), st.smiles.astype(str)))
    for d in Q + Qn:
        a = agg.loc[d["qk"]] if d["qk"] in agg.index else None
        d["libmax"] = float(a["cos"]) if a is not None else 0.0
        d["_hit_ik"] = str(a["ik"]) if a is not None else ""
        d["_hit_smi"] = smi_of.get(d["_hit_ik"], "") if a is not None else ""
        d["near"] = 0.6 <= d["libmax"] < 0.825

    def table(name, base, near_only=True):
        sub = [d for d in base if (d["near"] or not near_only) and len(d["S"]) >= 2]
        fires = [d for d in sub if d["_hit_smi"]]
        rows = []
        for d in fires:
            t2 = new_rank(d, d["_hit_smi"])
            rows.append(dict(qk=d["qk"], t=d["t"], t2=t2, delta=rr(t2) - rr(d["t"]),
                             libmax=round(d["libmax"], 4), half=d["h"],
                             truth_is_hit=bool(d["t"] and d["keys"][d["t"] - 1] == d["_hit_ik"])))
        units = sum(r["delta"] for r in rows)
        # null: same fire count, random lists from the region (without replacement), always a
        # non-truth structure promoted, i.e. exactly what a promotion rule does on a non-hit.
        null = []
        tops = {d["qk"]: d for d in sub}
        for _ in range(DRAWS):
            qs = rng.choice(sorted(tops), size=len(fires), replace=False) if len(fires) <= len(tops) else None
            if qs is None:
                qs = rng.choice(sorted(tops), size=len(fires), replace=True)
            s = 0.0
            for qk in qs:
                d = tops[str(qk)]
                s += rr(d["t"] + 1) - rr(d["t"]) if d["t"] else 0.0
            null.append(s)
        null = np.asarray(null)
        oracle = sum(1.0 - rr(r["t"]) for r in rows if r["t"] > 0)
        print(name, dict(region=len(sub), fires=len(fires),
                         fix=sum(r["delta"] > 1e-12 for r in rows),
                         hurt=sum(r["delta"] < -1e-12 for r in rows),
                         neutral=sum(abs(r["delta"]) <= 1e-12 for r in rows),
                         units=round(units, 4),
                         halves=[round(sum(r["delta"] for r in rows if r["half"] == h), 4) for h in (0, 1)],
                         null_mean=round(float(null.mean()), 4), null_p95=round(float(np.quantile(null, .95)), 4),
                         null_p_ge=round(float((np.sum(null >= units - 1e-12) + 1) / (len(null) + 1)), 4),
                         oracle_if_hit_were_truth=round(oracle, 4)))
        return rows, units, null

    rows_san, u_san, _ = table("A1 san order", Q)
    rows_nn, u_nn, _ = table("A1 nnpop order", Qn)
    print()
    for nm, base in (("san", Q), ("nnpop", Qn)):
        tr = Counter(d["t"] for d in base)
        print(nm, "truth ranks", dict(sorted(tr.items())), "rank1", tr[1], "present<=25", sum(v for k, v in tr.items() if k > 0))
        print(nm, "near n", sum(d["near"] for d in base), "near present", sum(1 for d in base if d["near"] and d["t"] > 0),
              "near rank1", sum(1 for d in base if d["near"] and d["t"] == 1))
    print()
    print("A1 nn rows:")
    for r in rows_nn:
        print(r)
    print()
    # break-even hit rate per fired list
    be = []
    for r in rows_nn:
        t = r["t"]
        loss = rr(t) - rr(t + 1) if t else 0.0
        gain = 1.0 - rr(t) if t else 1.0
        be.append(dict(qk=r["qk"], t=t, loss=round(loss, 4), gain=round(gain, 4),
                       p_star=round(loss / (gain + loss), 4) if (gain + loss) > 0 else None))
    print("break-even P(hit=truth) per fired list (nnpop):")
    for b in be:
        print(b)

    # production-side band share
    ev = pd.read_parquet(ROOT / "analysis/deepseek/p524_kaggle_out/frozen_candidate_evidence.parquet")
    per = ev.groupby("molecule_id").library_max.max()
    print()
    print("frozen evidence molecules", len(per))
    print("library_max bands", dict(Counter(np.select([per < 0.6, (per >= 0.6) & (per < 0.825), per >= 0.825],
                                                     ["<0.6", "0.6-0.825", ">=0.825"], default="?"))))
    print("quantiles", {q: round(float(per.quantile(q)), 3) for q in (.25, .5, .75, .9)})

    out = dict(rows_san=rows_san, rows_nn=rows_nn, units_san=round(u_san, 4), units_nn=round(u_nn, 4),
               break_even=be, frozen_bands=dict(Counter(np.select(
                   [per < 0.6, (per >= 0.6) & (per < 0.825), per >= 0.825], ["<0.6", "0.6-0.825", ">=0.825"],
                   default="?"))), frozen_n=int(len(per)))
    (W / "t13_libnear3.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf8")


if __name__ == "__main__":
    main()
