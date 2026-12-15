"""N1 primary: r5-hold-only independent sanpier list order (an_rstar_off convention)."""
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

import n1_leakfree as n

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"


def main():
    t0 = time.time()
    rng = np.random.default_rng(n.SEED)
    c41 = n.load_c41()
    Q, spectra = n.load_lists(c41, "san")
    n.prepare_votes(Q, c41)
    nonweak = lambda d: d["has_mh"] and not d["weak"] and len(d["S"]) >= 2
    weak = lambda d: d["has_mh"] and d["weak"] and len(d["S"]) >= 2
    either = lambda d: d["has_mh"] and len(d["S"]) >= 2
    valid = lambda d: d["rank2_valid"] and d["fused_margin"] > 0
    b, be = n.select_fires(Q, lambda d: valid(d) and d["votes"] == 4, 15, nonweak)
    bm = n.make_move_fires(b)
    d3, d3e = n.select_fires(Q, lambda d: valid(d) and d["votes"] == 3, 30, nonweak)
    dd, dde = n.select_fires(Q, lambda d: valid(d) and d["votes"] >= 3, 30, nonweak)
    w, we = n.select_fires(Q, lambda d: valid(d) and d["votes"] == 4, 15, weak)
    xx = sorted(dd + w, key=lambda d: (not d["weak"], -d["fused_margin"], -d["agreed_margin"], d["qk"]))
    results = [
        n.price("r2b 4/4 nonweak [M+H]+", Q, bm, [d for d in Q if nonweak(d)], rng, "sanpier proxy"),
        n.price("r2d 3/4-only add-on", Q, n.make_move_fires(d3), [d for d in Q if nonweak(d)], rng,
                "sanpier proxy; incremental to r2b"),
        n.price("r2d >=3/4 total", Q, n.make_move_fires(dd), [d for d in Q if nonweak(d)], rng, "sanpier proxy"),
        n.price("r2w 4/4 weak add-on", Q, n.make_move_fires(w), [d for d in Q if weak(d)], rng,
                "sanpier proxy; incremental to r2d"),
        n.price("r2x total", Q, n.make_move_fires(xx), [d for d in Q if either(d)], rng, "sanpier proxy"),
    ]
    after = n.apply_moves(Q, bm)
    isv, audit = n.run_isv(after, Q, spectra, bm, c41)
    (W / "n1_isv_san_audit.json").write_text(json.dumps(audit, indent=1, default=str), encoding="utf8")
    results.append(n.price("ISV after r2b", after, isv,
                           [d for d in after if len(d["S"]) >= 2 and d["qk"] not in bm], rng,
                           "after sanpier-proxy r2b; incremental"))
    sib, sib_elig = n.run_sib(after)
    results.append(n.price("SIB after r2b", after, sib, [d for d in after if len(d["S"]) >= 2], rng,
                           "after sanpier-proxy r2b; incremental"))
    net = n.run_net(after, Q, spectra, bm)
    results.append(n.price("NET after r2b", after, net,
                           [d for d in after if len(d["S"]) >= 2 and d["qk"] not in bm], rng,
                           "after sanpier-proxy r2b; incremental; conservative all-unchanged-list null"))
    diag = dict(lists=len(Q), halves=dict(fit=sum(d["h"] == 0 for d in Q), test=sum(d["h"] == 1 for d in Q)),
                base_truth_ranks=dict(Counter(d["t"] for d in Q)),
                nonweak_mh=sum(nonweak(d) for d in Q), weak_mh=sum(weak(d) for d in Q),
                eligible=dict(r2b=len(be), r2d3=len(d3e), r2d=len(dde), r2w=len(we)),
                caps_binding=dict(r2b=len(be) > 15, r2d=len(dde) > 30, r2w=len(we) > 15,
                                  isv=int(audit.get("stats", {}).get("eligible", 0)) > 15),
                isv_stats=audit.get("stats"), isv_reason=audit.get("reason"), sib_eligible=sib_elig,
                draws=n.DRAWS, seed=n.SEED, seconds=round(time.time() - t0, 1),
                missing=["library_max / frozen_candidate_evidence.parquet (guard open)",
                         "complete ICE/GL scores on the sanpier top 25 (neural-only fused-margin proxy)",
                         "ExtLib/VT snapshots required by _weak_group (positive-only proxy)",
                         "shipped post-STRAT lists (independent sanpier proxy)",
                         "PS-T VT runtime state: PSQ, _lib, _pk, TOWER and pool parent spectra"])
    out = dict(results=results, diagnostics=diag)
    (W / "n1_leakfree_san.json").write_text(json.dumps(out, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)),
                                            encoding="utf8")
    print(json.dumps(diag, indent=1, default=str))
    for r in results:
        print({k: r[k] for k in ("name", "fires", "fix", "hurt", "neutral", "units", "half0", "half1", "jitter_mean", "jitter_p95", "jitter_p_ge")})
    print("wrote", W / "n1_leakfree_san.json", "seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
