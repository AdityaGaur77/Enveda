"""C13_C part 1b on r5 clean: price arm a (ICE-blind, same-formula 4/4, max agreed margin) and a V10-ratio guard on wcap arm-b fires.
Writes work/c13_c2.json.
"""
import json
from pathlib import Path

import numpy as np

import n1_leakfree as n

W = Path(__file__).resolve().parent / "work"
M = n.MODELS


def main():
    rng = np.random.default_rng(1315)
    c41 = n.load_c41()
    Q, _ = n.load_lists(c41, "san")
    n.prepare_votes(Q, c41)
    cov = [d for d in Q if d["has_mh"] and len(d["S"]) >= 2]
    blind = [d for d in Q if not d["has_mh"] and len(d["S"]) >= 2]
    out = {}
    # arm a, as cell 41: challenger = same formula, distinct key, 4/4 raw over leader; pick max agreed z margin
    fa, rows = {}, []
    for d in blind:
        L, f0 = d["S"], d["formula"][0]
        Z = {m: c41["_c2_z"](L, d["raw"][m]) for m in M}
        best = None
        for j in range(1, len(L)):
            if not (f0 and d["formula"][j] == f0 and d["metric"][j] and d["metric"][j] != d["metric"][0]):
                continue
            if not all(d["raw"][m].get(L[j], np.nan) > d["raw"][m].get(L[0], np.nan) for m in M):
                continue
            ag = min(Z[m][L[j]] - Z[m][L[0]] for m in M)
            if best is None or ag > best[0]:
                best = (ag, j + 1)
        if best:
            fa[d["qk"]] = best[1]
            rows.append(dict(qk=d["qk"], rank=best[1], agreed=round(best[0], 3), t=d["t"], h=d["h"]))
    pa = n.price("arm a (r5 blind)", Q, fa, blind, rng, "whole arm a")
    out["arm_a"] = {k: v for k, v in pa.items() if k != "fire_rows"}
    out["arm_a_rows"] = rows
    # V10 ratio on arm-b fires
    base = [d for d in cov if d["rank2_valid"] and d["fused_margin"] > 0 and d["votes"] == 4]
    out["armb_v10_ratio"] = sorted(
        [dict(qk=d["qk"], weak=d["weak"], t=d["t"], delta=n.delta_for(d, 2),
              v10_ratio=round(d["raw"]["v10"][d["S"][1]] / max(d["raw"]["v10"][d["S"][0]], 1e-9), 2),
              v9_ratio=round(d["raw"]["v9"][d["S"][1]] / max(d["raw"]["v9"][d["S"][0]], 1e-9), 2)) for d in base],
        key=lambda r: r["v10_ratio"])
    (W / "c13_c2.json").write_text(json.dumps(out, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)), encoding="utf8")
    print(json.dumps(out["arm_a"], default=str))
    for r in rows:
        print(r)
    for r in out["armb_v10_ratio"]:
        print(r)


if __name__ == "__main__":
    main()
