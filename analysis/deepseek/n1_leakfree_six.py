"""Primary N1 price: r5-hold-only six-scorer cell-41 proxy with cached ICE/GL features.

This deliberately does not instantiate brsig_price.Bench (which also reads r5x and r8).
It builds only the 116 r5 hold rows, corrects brsig_price2's one-simulator weights to the
actual cell-41 values, then reuses n1_leakfree's metric/control and real ISV/SIB/NET runners.
"""
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import n1_leakfree as n
import brsig_build_inputs as BI
import brsig_price2 as P2

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
# Cell 41: only ICE = (.34 ICE, .26 V10, .14 V9, .14 CP, .12 V11).
# build_context swaps ice/gl for only-GL, so this single dict handles both cases correctly.
P2.LAM5 = dict(ice=0.34, gl=0.0, v10=0.26, v9=0.14, cp=0.14, v11=0.12)


def load_primary(c41):
    clean_df = pd.read_parquet(W / "r5_clean150.parquet")
    clean = set(clean_df.key.astype(str))
    hold = set((ROOT / "research/r1213/ft/hold_keys.txt").read_text().split())
    assert clean <= hold
    truth = dict(zip(clean_df.key.astype(str), clean_df.truth_skey.astype(str)))
    leak = set((W / "r5_leak_scored.txt").read_text().split())
    rows = BI.load_set("r5", "r5_scores_300.pkl", truth, None, leak=leak)
    assert {r["qk"] for r in rows} == clean and len(rows) == 116
    for r in rows:
        r["order"] = np.argsort(-np.nan_to_num(r["fused"], nan=-1e9), kind="stable")
    def raw_features(files, field):
        out = {}
        for filename in files:
            src = json.load(open(W / filename))
            for qk, rows in src.items():
                dest = out.setdefault(str(qk), {})
                for smi, value in rows.items():
                    # Raw outputs are SMILES -> float/null; also accept a detail record if present.
                    score = value.get(field) if isinstance(value, dict) else value
                    dest[str(smi)] = {field: score}
        return out
    # brsig_feats_ice.pkl is malformed (ice=None everywhere); use the finite raw model outputs.
    FI = raw_features(("brsig_ice_out.json", "brsig_ice_out2.json"), "ice")
    FG = raw_features(("brsig_gl_out.json",), "gl")
    C = P2.build_context(SimpleNamespace(rows=rows), FI, FG, mode="six")
    raw_rows = {str(r["qk"]): r for r in pd.read_pickle(W / "r5_scores_300.pkl")["rows"] if str(r["qk"]) in clean}
    sp = pd.read_parquet(W / "r5_spectra.parquet")
    sp = sp[sp.key.astype(str).isin(clean)].copy()
    sp["key"] = sp.key.astype(str)
    spectra = {qk: g.copy() for qk, g in sp.groupby("key")}
    formula, metric_key = c41["_c2_chem"]()
    Q = []
    for c in C:
        qk = c["qk"]
        rr = raw_rows[qk]
        raw0 = {m: {str(s): float(v) for s, v in zip(rr["smiles"], np.asarray(rr[m], float))} for m in n.MODELS}
        order = [int(i) for i in c["o6"]]
        S = [c["smis"][i] for i in order]
        keys = [c["keys"][i] for i in order]
        raw = {m: {s: raw0[m][s] for s in S} for m in n.MODELS}
        Z = {m: c41["_c2_z"](S, raw[m]) for m in n.MODELS}
        lead, chal = S[:2]
        rl = [raw[m][lead] for m in n.MODELS]
        rc = [raw[m][chal] for m in n.MODELS]
        votes = int(sum(x > y for x, y in zip(rc, rl))) if np.isfinite(rl + rc).all() else 0
        g = spectra[qk]
        pol = set(g.pol.astype(str).str.lower())
        weak = bool(pol <= {"positive", "pos", "+"})
        t = keys.index(truth[qk]) + 1 if truth[qk] in keys else 0
        assert (t if t else None) == c["trank6"], (qk, t, c["trank6"])
        Q.append(dict(qk=qk, h=n.half(qk), keys=keys, S=S, raw=raw, t=t, weak=weak,
                      has_mh=bool(g.adduct.astype(str).eq("[M+H]+").any()), covered=bool(c["covered"]),
                      has_ice=bool(c["has_ice"]), has_gl=bool(c["has_gl"]), n_pool=len(rr["keys"]),
                      formula=[formula(s) for s in S], metric=[metric_key(s) for s in S], Z=Z,
                      votes=votes, fused_margin=float(c["fused_margin"]),
                      agreed_margin=float(min(Z[m][chal] - Z[m][lead] for m in n.MODELS)),
                      rank2_valid=bool(metric_key(lead) and metric_key(chal) and metric_key(lead) != metric_key(chal)
                                       and chal not in {"", "C", "CC", "CCC"})))
    return Q, spectra, dict(ice=sum(d["has_ice"] for d in Q), gl=sum(d["has_gl"] for d in Q),
                            covered=sum(d["covered"] for d in Q),
                            ice_only=sum(d["has_ice"] and not d["has_gl"] for d in Q),
                            gl_only=sum(d["has_gl"] and not d["has_ice"] for d in Q),
                            both=sum(d["has_ice"] and d["has_gl"] for d in Q))


def main():
    t0 = time.time()
    rng = np.random.default_rng(n.SEED)
    c41 = n.load_c41()
    Q, spectra, coverage = load_primary(c41)
    nonweak = lambda d: d["covered"] and d["has_mh"] and not d["weak"] and len(d["S"]) >= 2
    weak = lambda d: d["covered"] and d["has_mh"] and d["weak"] and len(d["S"]) >= 2
    either = lambda d: d["covered"] and d["has_mh"] and len(d["S"]) >= 2
    valid = lambda d: d["rank2_valid"] and d["fused_margin"] > 0
    b, be = n.select_fires(Q, lambda d: valid(d) and d["votes"] == 4, 15, nonweak)
    bm = n.make_move_fires(b)
    d3, d3e = n.select_fires(Q, lambda d: valid(d) and d["votes"] == 3, 30, nonweak)
    dd, dde = n.select_fires(Q, lambda d: valid(d) and d["votes"] >= 3, 30, nonweak)
    w, we = n.select_fires(Q, lambda d: valid(d) and d["votes"] == 4, 15, weak)
    xx = sorted(dd + w, key=lambda d: (not d["weak"], -d["fused_margin"], -d["agreed_margin"], d["qk"]))
    results = [
        n.price("r2b 4/4 nonweak [M+H]+", Q, bm, [d for d in Q if nonweak(d)], rng, "six-scorer proxy"),
        n.price("r2d 3/4-only add-on", Q, n.make_move_fires(d3), [d for d in Q if nonweak(d)], rng,
                "six-scorer proxy; incremental to r2b"),
        n.price("r2d >=3/4 total", Q, n.make_move_fires(dd), [d for d in Q if nonweak(d)], rng, "six-scorer proxy"),
        n.price("r2w 4/4 weak add-on", Q, n.make_move_fires(w), [d for d in Q if weak(d)], rng,
                "six-scorer proxy; incremental to r2d"),
        n.price("r2x total", Q, n.make_move_fires(xx), [d for d in Q if either(d)], rng, "six-scorer proxy"),
    ]
    after = n.apply_moves(Q, bm)
    isv, audit = n.run_isv(after, Q, spectra, bm, c41)
    (W / "n1_isv_six_audit.json").write_text(json.dumps(audit, indent=1, default=str), encoding="utf8")
    results.append(n.price("ISV after r2b", after, isv,
                           [d for d in after if len(d["S"]) >= 2 and d["qk"] not in bm], rng,
                           "after six-scorer proxy r2b; incremental"))
    sib, sib_elig = n.run_sib(after)
    results.append(n.price("SIB after r2b", after, sib, [d for d in after if len(d["S"]) >= 2], rng,
                           "after six-scorer proxy r2b; incremental"))
    net = n.run_net(after, Q, spectra, bm)
    results.append(n.price("NET after r2b", after, net,
                           [d for d in after if len(d["S"]) >= 2 and d["qk"] not in bm], rng,
                           "after six-scorer proxy r2b; incremental; conservative all-unchanged-list null"))
    diag = dict(lists=len(Q), halves=dict(fit=sum(d["h"] == 0 for d in Q), test=sum(d["h"] == 1 for d in Q)),
                base_truth_ranks=dict(Counter(d["t"] for d in Q)), coverage=coverage,
                nonweak_mh_covered=sum(nonweak(d) for d in Q), weak_mh_covered=sum(weak(d) for d in Q),
                eligible=dict(r2b=len(be), r2d3=len(d3e), r2d=len(dde), r2w=len(we)),
                caps_binding=dict(r2b=len(be) > 15, r2d=len(dde) > 30, r2w=len(we) > 15,
                                  isv=int(audit.get("stats", {}).get("eligible", 0)) > 15),
                isv_stats=audit.get("stats"), isv_reason=audit.get("reason"), sib_eligible=sib_elig,
                draws=n.DRAWS, seed=n.SEED, seconds=round(time.time() - t0, 1),
                weights=dict(LAM6=P2.LAM6, LAM5=P2.LAM5, LAMA=P2.LAMA),
                missing=["library_max / frozen_candidate_evidence.parquet (guard open)",
                         "ExtLib/VT snapshots required by _weak_group (positive-only proxy)",
                         "shipped post-STRAT lists (six-scorer proxy over fused-neural top 25)",
                         "PS-T VT runtime state: PSQ, _lib, _pk, TOWER and pool parent spectra"])
    out = dict(results=results, diagnostics=diag)
    (W / "n1_leakfree_six.json").write_text(json.dumps(out, indent=1, default=lambda x: x.item() if hasattr(x, "item") else str(x)),
                                            encoding="utf8")
    print(json.dumps(diag, indent=1, default=str))
    for r in results:
        print({k: r[k] for k in ("name", "fires", "fix", "hurt", "neutral", "units", "half0", "half1", "jitter_mean", "jitter_p95", "jitter_p_ge")})
    print("wrote", W / "n1_leakfree_six.json", "seconds", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
