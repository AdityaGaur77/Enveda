"""T13 part 7: price the INSERT form of the arm (the shipped ExtLib promotes the hit even when the
hit is not a list member) on the production-restricted library_max, plus the oracle ceiling of the
near-miss band. Reuses work/t13_libnear_restricted.parquet (no cosine recompute)."""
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
    R = pd.read_parquet(W / "t13_libnear_restricted.parquet").set_index("qk")
    rows = []
    for order in ("san", "nnpop"):
        Q, _ = n1.load_lists(c41, order)
        for d in Q:
            a = R.loc[d["qk"]] if d["qk"] in R.index else None
            d["libmax"] = float(a["cos"]) if a is not None else 0.0
            d["_hit_ik"] = str(a["ik"]) if a is not None else ""
            d["_hit_smi"] = str(a["smiles"]) if a is not None else ""
            d["near"] = 0.6 <= d["libmax"] < 0.825
        near = [d for d in Q if d["near"] and d["_hit_smi"]]
        fired = [d for d in near if len(d["S"]) >= 2]
        all_d = np.zeros(len(Q))
        idx = {d["qk"]: i for i, d in enumerate(Q)}
        detail = []
        for d in fired:
            t2 = new_rank(d, d["_hit_smi"])
            dl = rr(t2) - rr(d["t"])
            all_d[idx[d["qk"]]] = dl
            detail.append(dict(qk=d["qk"], t=d["t"], t2=t2, delta=round(dl, 6), libmax=round(d["libmax"], 4),
                               hit_m=int(R.loc[d["qk"], "matches"]) if d["qk"] in R.index else 0,
                               hit_in_list=bool(d["_hit_smi"] in d["S"]), h=d["h"],
                               truth_is_hit=bool(d["t"] and d["keys"][d["t"] - 1] == d["_hit_ik"])))
        # null: insert a random non-truth structure on the same number of lists from the region
        qs = [d for d in fired]
        null = []
        for _ in range(DRAWS):
            s = 0.0
            for d in qs:
                pick = [c for c, k in zip(d["S"], d["keys"]) if not (d["t"] and k == d["keys"][d["t"] - 1])]
                if not pick:
                    continue
                s += rr(new_rank(d, pick[int(rng.integers(len(pick)))])) - rr(d["t"])
            null.append(s)
        null = np.asarray(null)
        units = float(all_d.sum())
        oracle = sum(1.0 - rr(d["t"]) for d in near if d["t"] > 0)
        rows.append(dict(order=order, region=len(near), fires=len(fired),
                         fix=sum(r["delta"] > 1e-12 for r in detail),
                         hurt=sum(r["delta"] < -1e-12 for r in detail),
                         neutral=sum(abs(r["delta"]) <= 1e-12 for r in detail),
                         truth_is_hit=sum(r["truth_is_hit"] for r in detail),
                         in_list=sum(r["hit_in_list"] for r in detail),
                         units=round(units, 6),
                         mrr_units_per_list=round(units / len(Q), 6),
                         half0=round(float(all_d[[d["h"] == 0 for d in Q]].sum()), 6),
                         half1=round(float(all_d[[d["h"] == 1 for d in Q]].sum()), 6),
                         null_mean=round(float(null.mean()), 6),
                         null_p95=round(float(np.quantile(null, 0.95)), 6),
                         null_p_ge=round(float((np.sum(null >= units - 1e-12) + 1) / (len(null) + 1)), 6),
                         oracle_band=round(oracle, 6),
                         oracle_band_per_list=round(oracle / len(Q), 6),
                         detail=detail))
    print(json.dumps(rows, indent=1, default=str))
    (W / "t13_libnear7.json").write_text(json.dumps(dict(results=rows), indent=1, default=str), encoding="utf8")


if __name__ == "__main__":
    main()
