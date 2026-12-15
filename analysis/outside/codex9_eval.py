"""TASK_CODEX9: popularity demotion gated by non-popularity spectral evidence."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
R1 = ROOT / "work" / "r1bench"
RATIO_GRID = (1.0, 1.5, 2.0, 3.0, 5.0, 10.0)
LAMBDA_GRID = (0.05, 0.10, 0.15, 0.20, 0.25, 0.35, 0.50)


def half(mid: str) -> str:
    return "fit" if int(hashlib.md5(str(mid).encode()).hexdigest(), 16) % 2 == 0 else "test"


def z(values):
    x = np.asarray(values, dtype=float)
    return (x - x.mean()) / (x.std() + 1e-9)


def order(scores, labels):
    # Stable lexical tie break makes the benchmark deterministic.
    return np.array(sorted(range(len(scores)), key=lambda i: (-float(scores[i]), str(labels[i]))), dtype=int)


def tie_rr(scores, truth, k=25):
    scores = np.asarray(scores, dtype=float)
    value = float(scores[truth])
    higher = int(np.sum(scores > value + 1e-12))
    tied = int(np.sum(np.isclose(scores, value, rtol=0, atol=1e-12)))
    if higher >= k:
        return 0.0
    return float(np.mean([1.0 / r for r in range(higher + 1, min(k, higher + tied) + 1)]))


def bootstrap_ci(delta, seed=0, n_boot=10000):
    delta = np.asarray(delta, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    means = delta[idx].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def summarize(rows, variant):
    rows = [r for r in rows if r["half"] == variant]
    d = np.array([r["new_rr"] - r["base_rr"] for r in rows], dtype=float)
    w = sum(r["base_top"] != r["new_top"] and r["new_top_truth"] for r in rows)
    l = sum(r["base_top"] != r["new_top"] and r["base_top_truth"] for r in rows)
    fires = sum(r["fired"] for r in rows)
    return {
        "n": len(rows),
        "fires": int(fires),
        "rank1_wins": int(w),
        "rank1_losses": int(l),
        "base_mrr25": float(np.mean([r["base_rr"] for r in rows])),
        "new_mrr25": float(np.mean([r["new_rr"] for r in rows])),
        "dMRR25": float(d.mean()),
        "bootstrap95": bootstrap_ci(d),
    }


def choose(rows, candidates, key):
    fit = [r for r in rows if r["half"] == "fit"]
    scored = []
    for c in candidates:
        d = np.array([r["arms"][key(c)]["new_rr"] - r["base_rr"] for r in fit], float)
        fires = int(sum(r["arms"][key(c)]["fired"] for r in fit))
        scored.append((float(d.mean()), c, int(np.sum(d > 0)), int(np.sum(d < 0)), fires))
    # Do not let a threshold that never fires win as a hidden no-op. Maximise fit
    # dMRR among firing settings; on an exact tie choose the more conservative one.
    active = [s for s in scored if s[4] > 0]
    best = max(active or scored, key=lambda x: (x[0], -float(x[1])))
    return best, scored


def apply_demote(base_order, base_scores, spectral, pops, labels, ratio):
    r1 = int(base_order[0])
    eligible = []
    for pos in range(1, min(5, len(base_order))):
        i = int(base_order[pos])
        if not (np.isfinite(pops[r1]) and np.isfinite(pops[i])):
            continue
        # The candidate must be substantially less popular, but spectrally preferred.
        if pops[r1] + 1e-12 < ratio * pops[i]:
            continue
        if not (spectral[i] > spectral[r1] + 1e-12):
            continue
        eligible.append(i)
    if not eligible:
        return np.asarray(base_order), False, None
    # If several qualify, choose the strongest non-popularity evidence.
    chosen = max(eligible, key=lambda i: (float(spectral[i]), -int(np.where(base_order == i)[0][0])))
    new = np.asarray([chosen] + [i for i in base_order if int(i) != chosen], dtype=int)
    return new, True, int(chosen)


def bench_rows():
    bench = json.loads((R1 / "bench_npc.json").read_text(encoding="utf-8"))
    nn = json.loads((R1 / "scores_neural_best_validation_model_npc.json").read_text(encoding="utf-8"))
    gl = json.loads((R1 / "scores_glacier_ftA_bench_npc.json").read_text(encoding="utf-8"))
    out = []
    for m in bench:
        ns = nn.get(m["mid"])
        gm = gl.get(m["mid"]) or {}
        if not ns or not gm:
            continue
        cs = [c for c in m["cands"] if c["key"] in ns]
        if len(cs) < 2 or not any(c["truth"] for c in cs):
            continue
        labels = [c["smiles"] for c in cs]
        sc = np.array([ns[c["key"]][2] for c in cs], float)
        gv = np.array([gm.get(c["smiles"], np.nan) for c in cs], float)
        if not np.isfinite(gv).any():
            continue
        gv = np.nan_to_num(gv, nan=float(np.nanmin(gv)))
        pop = np.array([c["pop"] for c in cs], float)
        if not np.isfinite(pop).all():
            continue
        spectral = z(sc) + z(gv)
        base_score = spectral + z(pop)
        bo = order(base_score, labels)
        truth = next(i for i, c in enumerate(cs) if c["truth"])
        base_rank_scores = base_score
        rec = dict(mid=str(m["mid"]), half=half(m["mid"]), scores=base_rank_scores,
                   truth=truth, base_order=bo, spectral=spectral, pop=pop, labels=labels)
        rec["base_rr"] = tie_rr(base_rank_scores, truth)
        rec["base_top"] = int(bo[0]); rec["base_top_truth"] = int(bo[0]) == truth
        rec["arms"] = {}
        for ratio in RATIO_GRID:
            no, fired, chosen = apply_demote(bo, base_score, spectral, pop, labels, ratio)
            s = np.full(len(cs), -np.inf, float)
            # Preserve score ties/ordering by using the order itself for the MRR arm.
            s[no] = np.arange(len(no), 0, -1, dtype=float)
            rec["arms"][ratio] = dict(order=no, new_rr=tie_rr(s, truth), fired=fired)
        for lam in LAMBDA_GRID:
            mild_score = spectral + (1.0 - lam) * z(pop)
            no = order(mild_score, labels)
            rec["arms"][lam] = dict(order=no, new_rr=tie_rr(mild_score, truth), fired=int(no[0] != bo[0]))
        out.append(rec)
    return out


def make_result_rows(records, setting, chosen):
    out = []
    for r in records:
        arm = r["arms"][chosen]
        no = np.asarray(arm["order"])
        out.append(dict(mid=r["mid"], half=r["half"], base_rr=r["base_rr"], new_rr=arm["new_rr"],
                        fired=bool(arm["fired"]), base_top=int(r["base_top"]), new_top=int(no[0]),
                        base_top_truth=bool(r["base_top_truth"]), new_top_truth=bool(no[0] == r["truth"]),
                        setting=setting))
    return out


def bench_eval(records):
    # Fit only on the fit half. The candidate gate itself is fixed before test scoring.
    ratio_best, ratio_grid = choose(records, RATIO_GRID, lambda x: x)
    ratio = ratio_best[1]
    mild_best, mild_grid = choose(records, LAMBDA_GRID, lambda x: x)
    lam = mild_best[1]
    demote = make_result_rows(records, "demote", ratio)
    mild = make_result_rows(records, "mild", lam)
    return {
        "n": len(records), "coverage_note": "neural + ftA GLACIER covered subset; 655 molecules",
        "frozen": {"demote_ratio": ratio, "mild_lambda": lam},
        "fit_grid_demote": [{"ratio": c, "fit_dMRR25": d, "wins": w, "losses": l, "fires": f} for d, c, w, l, f in ratio_grid],
        "fit_grid_mild": [{"lambda": c, "fit_dMRR25": d, "wins": w, "losses": l, "fires": f} for d, c, w, l, f in mild_grid],
        "demote_fit": summarize(demote, "fit"), "demote_test": summarize(demote, "test"),
        "mild_fit": summarize(mild, "fit"), "mild_test": summarize(mild, "test"),
        "rows": {"demote": demote, "mild": mild},
    }


def v69_records():
    parts = [pd.read_parquet(ROOT / "work" / f"out_v69-fair{k}" / "rank_rows.parquet") for k in range(3)]
    df = pd.concat(parts, ignore_index=True)
    pop = pd.read_csv(ROOT / "ext" / "dmitriigluzdov__casmi26-pubchem-popularity-prior" / "pool_popularity.csv",
                      usecols=["inchikey14", "pop"]).drop_duplicates("inchikey14")
    pmap = dict(zip(pop.inchikey14.astype(str), pop["pop"].astype(float)))
    out = []
    for mid, g in df.groupby(df.mid.astype(str), sort=False):
        g = g[g.final_rank <= 25].sort_values("final_rank", kind="stable")
        if len(g) < 2 or not (g.is_truth == 1).any():
            continue
        g = g.reset_index(drop=True)
        labels = g.smiles.astype(str).tolist()
        pops = np.array([pmap.get(str(k), np.nan) for k in g.key], float)
        spec = pd.to_numeric(g.fused_score, errors="coerce").to_numpy(float)
        if not np.isfinite(spec).all() or not np.isfinite(pops).any():
            continue
        bo = np.arange(len(g), dtype=int)
        truth = int(np.flatnonzero(g.is_truth.to_numpy() == 1)[0])
        base_score = -g.final_rank.to_numpy(float)
        rec = dict(mid=str(mid), half=half(mid), scores=base_score, truth=truth, base_order=bo,
                   spectral=spec, pop=pops, labels=labels)
        rec["base_rr"] = tie_rr(base_score, truth)  # final_rank is the deterministic shipped order
        rec["base_top"] = 0; rec["base_top_truth"] = truth == 0
        rec["arms"] = {}
        for ratio in RATIO_GRID:
            no, fired, _ = apply_demote(bo, base_score, spec, pops, labels, ratio)
            scores = np.full(len(g), -np.inf, float); scores[no] = np.arange(len(no), 0, -1, dtype=float)
            rec["arms"][ratio] = dict(order=no, new_rr=tie_rr(scores, truth), fired=fired)
        for lam in LAMBDA_GRID:
            # A mild popularity down-weight is a sensitivity check on the shipped order.
            # Missing pool entries have no popularity evidence and stay neutral.
            pz = np.zeros(len(pops), dtype=float)
            ok = np.isfinite(pops)
            pz[ok] = z(pops[ok])
            mild = spec + (1.0 - lam) * pz
            no = order(mild, labels)
            rec["arms"][lam] = dict(order=no, new_rr=tie_rr(np.where(np.isfinite(mild), mild, -np.inf), truth), fired=int(no[0] != 0))
        out.append(rec)
    return out


def secondary_eval(records):
    ratio_best, ratio_grid = choose(records, RATIO_GRID, lambda x: x)
    mild_best, mild_grid = choose(records, LAMBDA_GRID, lambda x: x)
    ratio, lam = ratio_best[1], mild_best[1]
    demote = make_result_rows(records, "demote", ratio)
    mild = make_result_rows(records, "mild", lam)
    return {
        "n": len(records), "base_definition": "shipped final_rank; spectral gate uses fused_score and pool_popularity.csv",
        "frozen": {"demote_ratio": ratio, "mild_lambda": lam},
        "fit_grid_demote": [{"ratio": c, "fit_dMRR25": d, "wins": w, "losses": l, "fires": f} for d, c, w, l, f in ratio_grid],
        "fit_grid_mild": [{"lambda": c, "fit_dMRR25": d, "wins": w, "losses": l, "fires": f} for d, c, w, l, f in mild_grid],
        "demote_fit": summarize(demote, "fit"), "demote_test": summarize(demote, "test"),
        "mild_fit": summarize(mild, "fit"), "mild_test": summarize(mild, "test"),
    }


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items() if k != "rows"}
    if isinstance(obj, list):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    return obj


if __name__ == "__main__":
    br = bench_rows()
    sr = v69_records()
    result = {"primary_bench_npc": bench_eval(br), "secondary_v69_fair": secondary_eval(sr)}
    path = ROOT / "analysis" / "outside" / "codex9_results.json"
    path.write_text(json.dumps(clean(result), indent=2), encoding="utf-8")
    print(json.dumps(clean(result), indent=2))
