"""T13_CAPS: leak-free r5 cap curves and v69 reach-only cross-checks.

Prices use ONLY the 116 r5-clean hold lists through n1_leakfree_san's proxy.
v69/web1208 is used for eligible counts/denominators only, never for fix/hurt
or MRR prices, because the deployed final V checkpoints trained on those rows.
No notebook writes, pushes, or submissions.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

import n1_leakfree as n

ROOT = Path(__file__).resolve().parents[2]
W = ROOT / "analysis/deepseek/work"
OUT = W / "t13_caps.json"
CELL_OUT = W / "t13_caps_cell41.txt"
CAPS = (15, 30, 50, 80, None)
DRAWS = 2000
SEED = 121212


def json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def compact_price(result):
    keys = (
        "name", "region", "fires", "fix", "hurt", "neutral", "units",
        "half0", "half1", "jitter_mean", "jitter_p95", "jitter_p_ge", "draws",
    )
    return {k: result[k] for k in keys}


def r5_cap_sweep():
    """Cap totals and, separately, the decision-relevant increments over cap 30."""
    rng = np.random.default_rng(SEED)
    c41 = n.load_c41()
    Q, _ = n.load_lists(c41, "san")
    n.prepare_votes(Q, c41)
    regions = {
        "nonweak": lambda d: d["has_mh"] and not d["weak"] and len(d["S"]) >= 2,
        "weak": lambda d: d["has_mh"] and d["weak"] and len(d["S"]) >= 2,
    }
    valid = lambda d: d["rank2_valid"] and d["fused_margin"] > 0 and d["votes"] == 4
    output = {"lists": len(Q), "seed": SEED, "draws": DRAWS, "regions": {}}
    for name, region_fn in regions.items():
        region = [d for d in Q if region_fn(d)]
        _, eligible = n.select_fires(Q, valid, 10**6, region_fn)
        by_qk = {d["qk"]: d for d in Q}
        ledger = []
        for i, d in enumerate(eligible, 1):
            ledger.append({
                "eligible_order": i,
                "qk": d["qk"],
                "half": "test" if d["h"] else "fit",
                "truth_rank": d["t"],
                "delta": n.delta_for(d, 2),
                "fused_margin": d["fused_margin"],
                "agreed_margin": d["agreed_margin"],
            })
        totals = []
        increments = []
        for cap in CAPS:
            k = len(eligible) if cap is None else cap
            selected = eligible[:k]
            result = n.price(
                f"r5 {name} cap {cap if cap is not None else 'unlimited'} total",
                Q, n.make_move_fires(selected), region, rng,
                "sanpier proxy; 4/4; library guard unavailable/open",
            )
            totals.append({"cap": cap, "eligible_available": len(eligible),
                           "selected": len(selected), **compact_price(result)})
        # Price the already-run 15->30 band and each requested 30->K band
        # directly on the untouched base. Adjacent-band subtraction is therefore
        # unnecessary, and every requested arm gets its own matched jitter draw.
        for previous, cap in [(15, 30)] + [(30, x) for x in (50, 80, None)]:
            k = len(eligible) if cap is None else cap
            added = eligible[previous:k]
            inc = n.price(
                f"r5 {name} cap {previous}->{cap if cap is not None else 'unlimited'} increment",
                Q, n.make_move_fires(added), region, rng,
                "increment only; sanpier proxy; same region and rank-2 move jitter",
            )
            increments.append({"from": previous, "to": cap,
                               "added_eligible_available": len(added),
                               **compact_price(inc)})
        output["regions"][name] = {
            "region_lists": len(region),
            "stratum_lists_including_uncovered": sum((not d["weak"]) if name == "nonweak" else d["weak"] for d in Q),
            "eligible": len(eligible),
            "eligible_rate": len(eligible) / len(region),
            "totals": totals,
            "increments": increments,
            "ledger": ledger,
        }
        assert all(d["qk"] in by_qk for d in eligible)
    return output


def v69_reach_only():
    """Reproduce r3_rule's 4/4 eligibility mask, but emit counts only (no prices)."""
    c = pd.read_parquet(W / "web1208_v69_cands.parquet")
    scores = {x["qk"]: x for x in pickle.load(open(W / "web1208_v69_scores.pkl", "rb"))["rows"]}
    f = pd.read_parquet(W / "r13_fires.parquet").set_index("qk")
    scorers = ("v10", "v9", "cp", "v11")

    def z(v):
        v = np.asarray(v, float)
        ok = np.isfinite(v)
        v = np.where(ok, v, np.nanmean(v) if ok.any() else 0.0)
        s = v.std()
        return (v - v.mean()) / s if s > 0 else v * 0

    rows = []
    for qk, g in c.groupby("qk"):
        if qk not in f.index:
            continue
        g = g.sort_values("final_rank")
        smiles = list(g.smiles)
        x = scores[qk]
        pos = {str(s): i for i, s in enumerate(x["smiles"])}
        try:
            order = [pos[s] for s in smiles]
        except KeyError:
            continue
        Z = np.array([z(np.asarray(x[a], float)[order]) for a in scorers])
        unanimous = len(smiles) > 1 and bool((Z[:, 1] > Z[:, 0]).all())
        meta = f.loc[qk]
        rows.append({
            "qk": qk,
            "lib": float(meta.lib),
            "weak": bool(meta.pol == "pos"),
            "has_mh": bool(meta.has_mh),
            "unanimous_rank2": unanimous,
        })
    d = pd.DataFrame(rows)
    low = d.lib < 0.825
    regions = {
        "nonweak": low & ~d.weak & d.has_mh,
        "weak": low & d.weak & d.has_mh,
    }
    out = {"rows_reconstructed": len(d), "truth_prices_computed": False, "regions": {}}
    for name, mask in regions.items():
        eligible = mask & d.unanimous_rank2
        region_n = int(mask.sum())
        eligible_n = int(eligible.sum())
        out["regions"][name] = {
            "region_lists": region_n,
            "eligible": eligible_n,
            "eligible_rate": eligible_n / region_n,
            "eligible_qk": d.loc[eligible, "qk"].astype(str).tolist(),
        }
    # Denominator audit: do not silently mix low-lib/covered rates with all-list rates.
    audit = {}
    for weak_name, weak_mask in (("nonweak", ~d.weak), ("weak", d.weak)):
        audit[weak_name] = {
            "all": int(weak_mask.sum()),
            "low_lib": int((weak_mask & low).sum()),
            "covered": int((weak_mask & d.has_mh).sum()),
            "low_lib_covered": int((weak_mask & low & d.has_mh).sum()),
        }
    out["denominator_audit"] = audit
    return out


def hidden_estimates(r5, v69):
    """Extrapolate each bench separately to the known 130/270 hidden strata."""
    hidden_regions = {"nonweak": 130, "weak": 270}
    out = {"hidden_region_lists": hidden_regions, "public_lists_assumed": 125, "sources": {}}
    for source, data in (("r5", r5), ("v69_reach_only", v69)):
        out["sources"][source] = {}
        for name, hidden_n in hidden_regions.items():
            r = data["regions"][name]
            estimate = hidden_n * r["eligible_rate"]
            by_cap = {}
            for cap in CAPS:
                selected = estimate if cap is None else min(estimate, cap)
                added_over_30 = max(0.0, selected - min(estimate, 30))
                by_cap[str(cap) if cap is not None else "unlimited"] = {
                    "expected_selected": selected,
                    "expected_added_over_cap30": added_over_30,
                }
            out["sources"][source][name] = {
                "rate": r["eligible_rate"], "estimated_eligible_on_400": estimate,
                "by_cap": by_cap,
            }
    # The requested conditional-rate extrapolation applies a covered-region rate
    # to a whole hidden stratum. Keep that t12-comparable estimate above, but also
    # expose how much of it disappears when coverage is included in the denominator.
    sensitivity = {}
    for name, hidden_n in hidden_regions.items():
        r5r = r5["regions"][name]
        v69r = v69["regions"][name]
        va = v69["denominator_audit"][name]
        scenarios = {
            "r5_has_mh_joint_guard_still_open": (r5r["eligible"], r5r["stratum_lists_including_uncovered"]),
            "v69_low_lib_coverage_joint": (v69r["eligible"], va["low_lib"]),
            "v69_all_stratum_joint": (v69r["eligible"], va["all"]),
        }
        sensitivity[name] = {}
        for label, (eligible, denominator) in scenarios.items():
            estimate = hidden_n * eligible / denominator
            sensitivity[name][label] = {
                "numerator": eligible, "denominator": denominator,
                "estimated_eligible_on_400": estimate,
                "added_at_50_over_30": max(0.0, min(estimate, 50) - min(estimate, 30)),
                "added_at_80_over_30": max(0.0, min(estimate, 80) - min(estimate, 30)),
                "added_unlimited_over_30": max(0.0, estimate - min(estimate, 30)),
            }
    out["coverage_sensitivity"] = sensitivity
    return out


def dump_wcap_cell():
    path = next((ROOT / "kaggle/p531wcap").glob("*.ipynb"))
    nb = json.loads(path.read_text(encoding="utf8"))
    source = "".join(nb["cells"][41]["source"])
    CELL_OUT.write_text(source, encoding="utf8")
    interesting = []
    for i, line in enumerate(source.splitlines(), 1):
        if any(token in line for token in ("C2_CAP", "sel =", "fires['b']", "fires[\"b\"]", "fired_weak", "eligible")):
            interesting.append({"line": i, "source": line})
    return {"path": str(path.relative_to(ROOT)), "cell_index": 41,
            "cell_count": len(nb["cells"]), "interesting_lines": interesting}


def main():
    n.DRAWS = DRAWS
    cell = dump_wcap_cell()
    r5 = r5_cap_sweep()
    v69 = v69_reach_only()
    estimates = hidden_estimates(r5, v69)
    output = {
        "task": "T13_CAPS",
        "base": "kaggle/p531wcap",
        "price_universe": "116 r5-clean hold lists only; sanpier proxy from n1_leakfree_san",
        "v69_role": "eligible reach only; no truth outcomes or MRR prices",
        "cell41": cell,
        "r5": r5,
        "v69": v69,
        "hidden_estimates": estimates,
        "board_constraints": {
            "r2w_public": 0.539,
            "wcap_public": 0.543,
            "combined_change": "both arm-b slice caps 15->30",
            "net_public_flips": 1,
            "slice_attribution_identified": False,
            "logical_minimum": "at least one slice had >15 eligible and at least one added public fire; not proof either slice had >30",
        },
        "missing": [
            "real hidden-set eligible counts and fire audit",
            "r5 library_max and frozen_candidate_evidence.parquet (library guard open)",
            "r5 production post-STRAT lists and ExtLib/VT weak snapshots",
            "complete r5 ICE/GL scores on the sanpier top 25 (neural-only fused-margin proxy)",
        ],
    }
    OUT.write_text(json.dumps(output, indent=1, default=json_default), encoding="utf8")
    print("wrote", OUT)
    print("cell41", json.dumps(cell, indent=1))
    for source in ("r5", "v69"):
        data = r5 if source == "r5" else v69
        for name, r in data["regions"].items():
            print(source, name, "eligible", r["eligible"], "/", r["region_lists"],
                  "rate", round(r["eligible_rate"], 6))
    for name in ("nonweak", "weak"):
        print("\nR5 TOTALS", name)
        for row in r5["regions"][name]["totals"]:
            print({k: row[k] for k in ("cap", "selected", "fires", "fix", "hurt", "neutral", "units",
                                       "half0", "half1", "jitter_p95", "jitter_p_ge")})
        print("R5 INCREMENTS", name)
        for row in r5["regions"][name]["increments"]:
            print({k: row[k] for k in ("from", "to", "fires", "fix", "hurt", "neutral", "units",
                                       "half0", "half1", "jitter_p95", "jitter_p_ge")})
    print("\nHIDDEN ESTIMATES")
    print(json.dumps(estimates, indent=1))


if __name__ == "__main__":
    main()
