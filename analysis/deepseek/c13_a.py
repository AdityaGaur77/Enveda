"""C13_A: why arm-b caps 15->30 helped, and 2 'more of the same kind' one-liners, priced on r5 clean (116) only.
Reuses n1_leakfree (sanpier order proxy, guard open, neural-only fused margin, positive-only = weak proxy).
P1 = arm-b rank-2 rule also on ICE-blind lists (no [M+H]+); P2 = arm-b rank-3 fallback when rank 2 fails 4/4.
"""
import json
from pathlib import Path

import numpy as np

import n1_leakfree as n

W = Path(__file__).resolve().parent / "work"
M = n.MODELS


def votes_at(d, j):
    """4/4 check of list rank j+1 against the leader, as cell 41 does (raw scores, distinct metric key)."""
    L = d["S"]
    if j >= len(L) or L[j] in {"", "C", "CC", "CCC"} or not d["metric"][0] or not d["metric"][j] or d["metric"][j] == d["metric"][0]:
        return False
    return all(d["raw"][m].get(L[j], np.nan) > d["raw"][m].get(L[0], np.nan) for m in M)


def main():
    rng = np.random.default_rng(1313)
    c41 = n.load_c41()
    Q, _ = n.load_lists(c41, "san")
    n.prepare_votes(Q, c41)
    ok2 = lambda d: d["rank2_valid"] and d["fused_margin"] > 0 and d["votes"] == 4
    cov = [d for d in Q if d["has_mh"] and len(d["S"]) >= 2]
    blind = [d for d in Q if not d["has_mh"] and len(d["S"]) >= 2]
    base = {d["qk"] for d in cov if ok2(d)}          # wcap arm b on r5 (caps 30 never bind here: 7 + 17)
    out = dict(lists=len(Q), covered=len(cov), blind=len(blind), base_fires=len(base))
    # truth-rank mix of the base fires vs the rest: what 'kind' fixes
    out["base_truth_rank"] = {k: sorted(d["t"] for d in cov if (d["qk"] in base) == k) for k in (True, False)}
    p1 = {d["qk"]: 2 for d in blind if ok2(d)}
    p2 = {d["qk"]: 3 for d in cov if d["qk"] not in base and votes_at(d, 2)}
    res = [n.price("P1 arm-b rank-2 on ICE-blind", Q, p1, blind, rng, "incremental to wcap") if p1 else dict(name="P1", fires=0),
           n.price("P2 arm-b rank-3 fallback", Q, p2, [d for d in cov if d["qk"] not in base and len(d["S"]) >= 3], rng,
                   "incremental to wcap")]
    out["results"] = res
    (W / "c13_a.json").write_text(json.dumps(out, indent=1, default=str), encoding="utf8")
    print({k: v for k, v in out.items() if k != "results"})
    for r in res:
        print({k: r.get(k) for k in ("name", "region", "fires", "fix", "hurt", "neutral", "units", "half0", "half1", "jitter_mean", "jitter_p95", "jitter_p_ge")})
        for f in r.get("fire_rows", []):
            print("   ", f)


if __name__ == "__main__":
    main()
