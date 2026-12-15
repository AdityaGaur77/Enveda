"""C13_C part 1 on r5 clean (116, leak-free), base = wcap arm b (4/4 rank-2, covered lists, caps never bind on r5).
 a) 3/4 vote + strict fused margin T (incremental to wcap), random-swap control 2000 draws, md5 halves.
 b) arm-a reach on ICE-blind lists (same-formula 4/4), for the 400-list scaling.
 c) wrong-spectrum filter: rescore the sanpier top-25 slate of every arm-b fire with R8_NULLSPEC=1 (random peak m/z, same
    intensities; all 4 models). Drop the fire when the challenger still beats the leader on >= k of 4 models.
Writes work/c13_c.json. No notebook writes.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["R8_SKIP"] = "none"          # score v10, v9, cp, v11 (SKIP is read at import)
os.environ["R8_NULLSPEC"] = "1"
import numpy as np
import pandas as pd

import n1_leakfree as n
import r8_score as S

W = Path(__file__).resolve().parent / "work"
M = n.MODELS


def main():
    t0 = time.time()
    rng = np.random.default_rng(1314)
    c41 = n.load_c41()
    Q, _ = n.load_lists(c41, "san")
    n.prepare_votes(Q, c41)
    cov = [d for d in Q if d["has_mh"] and len(d["S"]) >= 2]
    blind = [d for d in Q if not d["has_mh"] and len(d["S"]) >= 2]
    base = [d for d in cov if d["rank2_valid"] and d["fused_margin"] > 0 and d["votes"] == 4]
    bq = {d["qk"] for d in base}
    rest = [d for d in cov if d["qk"] not in bq]
    out = dict(lists=len(Q), covered=len(cov), blind=len(blind), base_fires=len(base))

    # a) 3/4 + strict margin
    a = []
    for T in (0.0, 0.5, 1.0, 1.5):
        f = {d["qk"]: 2 for d in rest if d["rank2_valid"] and d["votes"] == 3 and d["fused_margin"] > T}
        a.append(dict(T=T, **({k: v for k, v in n.price(f"3/4 fused>{T}", Q, f, rest, rng, "incr. to wcap").items() if k != "fire_rows"}
                               if f else dict(fires=0))))
    out["three_of_four"] = a

    # b) arm-a reach (same formula, 4/4 raw over the leader) on blind lists
    def arm_a(d):
        L, f0 = d["S"], d["formula"][0]
        return any(f0 and d["formula"][j] == f0 and d["metric"][j] and d["metric"][j] != d["metric"][0]
                   and all(d["raw"][m].get(L[j], np.nan) > d["raw"][m].get(L[0], np.nan) for m in M) for j in range(1, len(L)))
    out["arm_a_eligible"] = sum(arm_a(d) for d in blind)

    # c) null-spectrum rescoring of the arm-b fires
    sp = pd.read_parquet(W / "r5_spectra.parquet")
    by_sp = {str(k): g.to_dict("records") for k, g in sp.groupby("key")}
    S._init(8)
    rows = []
    for d in base:
        r = S.score_query((d["qk"], d["keys"], d["S"], by_sp[d["qk"]][:3]))
        null_votes = sum(float(r[m][1]) > float(r[m][0]) for m in M if np.isfinite(r[m][0]) and np.isfinite(r[m][1]))
        rows.append(dict(qk=d["qk"], h=d["h"], weak=d["weak"], t=d["t"], delta=n.delta_for(d, 2),
                         fused=round(d["fused_margin"], 3), null_votes=int(null_votes)))
        print(rows[-1], flush=True)
    out["null_rows"] = rows
    filt = []
    for k in (4, 3, 2):
        drop = {r["qk"]: 2 for r in rows if r["null_votes"] >= k}
        # price of the DROP = minus the dropped fires' deltas; control = drop the same number of random base fires
        dsum = -sum(r["delta"] for r in rows if r["qk"] in drop)
        null = []
        for _ in range(2000):
            pick = rng.choice(len(rows), size=len(drop), replace=False) if drop else []
            null.append(-sum(rows[i]["delta"] for i in pick))
        null = np.asarray(null)
        filt.append(dict(k=k, dropped=len(drop), units=dsum,
                         fix_removed=sum(r["delta"] > 0 for r in rows if r["qk"] in drop),
                         hurt_removed=sum(r["delta"] < 0 for r in rows if r["qk"] in drop),
                         half0=-sum(r["delta"] for r in rows if r["qk"] in drop and r["h"] == 0),
                         half1=-sum(r["delta"] for r in rows if r["qk"] in drop and r["h"] == 1),
                         jitter_mean=round(float(null.mean()), 4), jitter_p95=round(float(np.quantile(null, .95)), 4),
                         jitter_p_ge=round(float((np.sum(null >= dsum - 1e-12) + 1) / (len(null) + 1)), 4)))
    out["null_filter"] = filt
    out["seconds"] = round(time.time() - t0, 1)
    (W / "c13_c.json").write_text(json.dumps(out, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf8")
    print(json.dumps({k: v for k, v in out.items() if k != "null_rows"}, indent=1, default=str))


if __name__ == "__main__":
    main()
