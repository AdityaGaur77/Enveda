"""Ring2 judge: same protocol as analysis/outside/codex4_eval.py.

The only changes are the imported discriminator (ring-opening two-bond cuts)
and two extra report blocks: the T2 ring-system subgroup and the fragment cap
census.  All metric code is copied unchanged from the codex4 harness.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
from ce_fps_ring2 import FRAG_CAP, candidate_fragments, score_candidate_components  # noqa: E402

OUT = HERE / "ring2_results.json"
PREV = ROOT / "analysis/outside/codex4_scores.parquet"
PANEL = ROOT / "analysis/outside/rebuilt_queries"
ISO75 = ROOT / "analysis/deepseek/work/iso75_final.csv"


def md5_split(mid: str) -> int:
    return int(hashlib.md5(mid.encode()).hexdigest()[-2:], 16) % 2


def z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    s = float(x.std())
    return (x - float(x.mean())) / s if s > 1e-12 else np.zeros_like(x)


def tie_rr(scores: np.ndarray, truth: int, k: int = 25) -> float:
    if truth < 0 or truth >= len(scores):
        return 0.0
    v = float(scores[truth])
    eq = np.isclose(np.asarray(scores, float), v, rtol=0.0, atol=1e-12)
    higher = int(np.sum(np.asarray(scores, float) > v + 1e-12))
    tied = int(eq.sum())
    if higher >= k:
        return 0.0
    last = min(k, higher + tied)
    return float(np.mean([1.0 / r for r in range(higher + 1, last + 1)]))


def unique_top1(scores: np.ndarray, truth: int) -> bool:
    if truth < 0 or truth >= len(scores):
        return False
    v = float(scores[truth])
    return bool(v == float(np.max(scores)) and np.sum(np.isclose(scores, v, rtol=0.0, atol=1e-12)) == 1)


def ci95(x: np.ndarray, seed: int = 0, nboot: int = 10000) -> list[float]:
    x = np.asarray(x, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(nboot, len(x)))
    return [float(np.percentile(x[idx].mean(axis=1), 2.5)),
            float(np.percentile(x[idx].mean(axis=1), 97.5))]


def load_rows() -> pd.DataFrame:
    rows = []
    for fair in range(3):
        d = pd.read_parquet(ROOT / f"work/out_v69-fair{fair}/rank_rows.parquet")
        d["fair"] = fair
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    assert d.mid.nunique() == 234 and d.groupby("mid").is_truth.sum().eq(1).all()
    d = d.sort_values(["mid", "final_rank"], kind="stable")
    d = d.groupby("mid", sort=False, group_keys=False).head(25).copy()
    assert d.mid.nunique() == 234 and len(d) == 5826
    assert int(d.groupby("mid").is_truth.sum().eq(1).sum()) == 230
    return d.reset_index(drop=True)


def load_queries(mids: set[str]) -> tuple[dict[str, list[dict]], dict[str, bool]]:
    qparts = [pd.read_parquet(PANEL / f"sim{k}_test.parquet") for k in range(6)]
    q = pd.concat(qparts, ignore_index=True)
    q = q[q.molecule_id.isin(mids)].copy()
    assert q.molecule_id.nunique() == 234
    spectra: dict[str, list[dict]] = {}
    multi: dict[str, bool] = {}
    for mid, g in q.groupby("molecule_id", sort=False):
        out = []
        by_adduct: dict[str, set[float]] = {}
        for r in g.itertuples(index=False):
            ce = r.collision_energy_ev
            try:
                ce_arr = np.asarray(ce, dtype=float).ravel() if ce is not None else np.zeros(0)
            except (TypeError, ValueError):
                ce_arr = np.zeros(0)
            ce_arr = ce_arr[np.isfinite(ce_arr)]
            out.append({"mz": np.asarray(r.ms2_mzs, dtype=float),
                        "it": np.asarray(r.ms2_normalized_intensities, dtype=float),
                        "adduct": str(r.adduct), "mode": str(r.ionization_mode),
                        "ce_ev": tuple(float(x) for x in ce_arr)})
            if len(ce_arr):
                by_adduct.setdefault(str(r.adduct), set()).update(float(x) for x in ce_arr)
        spectra[str(mid)] = out
        multi[str(mid)] = any(len(vals) >= 2 for vals in by_adduct.values())
    return spectra, multi


def fragment_census(rows: pd.DataFrame) -> dict:
    t0 = time.perf_counter()
    smis = rows.smiles.drop_duplicates().tolist()
    stats = [candidate_fragments(s) for s in smis]
    elapsed = time.perf_counter() - t0
    metas = [x[1] for x in stats if x]
    nf = np.array([m["n_frags"] for m in metas], float)
    k2 = np.array([m["n_frags_k2"] for m in metas], float)
    return {"cap": FRAG_CAP, "unique_smiles": len(smis), "parsed": len(metas),
            "n_frags_max": int(nf.max()) if len(nf) else 0,
            "n_frags_mean": float(nf.mean()) if len(nf) else 0.0,
            "n_frags_median": float(np.median(nf)) if len(nf) else 0.0,
            "n_frags_p90": float(np.percentile(nf, 90)) if len(nf) else 0.0,
            "n_k2_max": int(k2.max()) if len(k2) else 0,
            "n_k2_mean": float(k2.mean()) if len(k2) else 0.0,
            "capped_candidates": int(sum(m["capped"] > 0 for m in metas)),
            "enumeration_seconds": float(elapsed)}


def score_all(rows: pd.DataFrame, spectra: dict[str, list[dict]], workers: int = 4) -> dict:
    groups = [(mid, g.copy()) for mid, g in rows.groupby("mid", sort=False)]

    def one(item):
        mid, g = item
        t0 = time.perf_counter()
        comps = [score_candidate_components(spectra[mid], smi) for smi in g.smiles]
        cols = {k: np.array([c[k] for c in comps]) for k in
                ("score", "coverage", "path", "n_frags", "capped")}
        return mid, cols, time.perf_counter() - t0

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(one, groups))
    wall = time.perf_counter() - t0
    by_mid = {mid: cols for mid, cols, _ in out}
    elapsed = np.array([x[2] for x in out], dtype=float)
    runtime = {"workers": workers, "molecules": len(out), "candidates": int(len(rows)),
               "scoring_wall_seconds": float(wall), "aggregate_seconds": float(elapsed.sum()),
               "mean_cpu_seconds_per_molecule": float(elapsed.mean()),
               "median_cpu_seconds_per_molecule": float(np.median(elapsed)),
               "p90_cpu_seconds_per_molecule": float(np.percentile(elapsed, 90))}
    score_rows = []
    for mid, g in rows.groupby("mid", sort=False):
        cols = by_mid[mid]
        for i, (_, r) in enumerate(g.iterrows()):
            score_rows.append({"mid": mid, "i": i, "final_rank": int(r.final_rank),
                               "fused_score": float(r.fused_score), "is_truth": int(r.is_truth),
                               "full": float(cols["score"][i]), "coverage": float(cols["coverage"][i]),
                               "path": float(cols["path"][i]), "n_frags": int(cols["n_frags"][i]),
                               "capped": int(cols["capped"][i])})
    pd.DataFrame(score_rows).to_parquet(HERE / "ring2_scores.parquet", index=False)
    return {"scores": by_mid, "runtime": runtime}


def arm(rows: pd.DataFrame, score_map: dict[str, np.ndarray], base_kind: str = "final_rank") -> dict:
    recs = []
    for mid, g in rows.groupby("mid", sort=False):
        hits = np.flatnonzero(g.is_truth.to_numpy() == 1)
        truth = int(hits[0]) if len(hits) else -1
        base_raw = -g.final_rank.to_numpy(float) if base_kind == "final_rank" else g.fused_score.to_numpy(float)
        recs.append((mid, truth, z(base_raw), z(score_map[mid])))
    fit = [r for r in recs if md5_split(r[0]) == 0]
    test = [r for r in recs if md5_split(r[0]) == 1]
    grid = np.arange(-2.0, 2.0001, 0.05)
    fit_mrr = [float(np.mean([tie_rr(b + w * d, t) for _, t, b, d in fit])) for w in grid]
    best = max(range(len(grid)), key=lambda i: (fit_mrr[i], -abs(grid[i]), -grid[i]))
    w = float(grid[best])
    base_rr = np.array([tie_rr(b, t) for _, t, b, _ in test])
    fused_rr = np.array([tie_rr(b + w * d, t) for _, t, b, d in test])
    base_top = [unique_top1(b, t) for _, t, b, _ in test]
    fused_top = [unique_top1(b + w * d, t) for _, t, b, d in test]
    wins = sum(f and not b for b, f in zip(base_top, fused_top))
    losses = sum(b and not f for b, f in zip(base_top, fused_top))
    return {"weight": w, "fit_n": len(fit), "test_n": len(test),
            "fit_mrr25": fit_mrr[best], "test_mrr25": float(fused_rr.mean()),
            "base_test_mrr25": float(base_rr.mean()), "delta_mrr25": float((fused_rr - base_rr).mean()),
            "delta_ci95": ci95(fused_rr - base_rr), "rank1_wins": int(wins),
            "rank1_losses": int(losses),
            "rank1_ties_base": int(len(test) - sum(base_top)),
            "rank1_ties_fused": int(len(test) - sum(fused_top))}


def standalone(rows: pd.DataFrame, score_map: dict[str, np.ndarray]) -> dict:
    rr, top = [], []
    for mid, g in rows.groupby("mid", sort=False):
        hits = np.flatnonzero(g.is_truth.to_numpy() == 1)
        t = int(hits[0]) if len(hits) else -1
        s = score_map[mid]
        rr.append(tie_rr(s, t)); top.append(unique_top1(s, t))
    return {"mrr25": float(np.mean(rr)), "top1_unique": int(sum(top)), "n": len(rr)}


def t2_block(rows: pd.DataFrame, ring_map: dict[str, np.ndarray],
             prev: pd.DataFrame, weight: float) -> dict:
    t2 = pd.read_csv(ISO75)[["mid", "audit_type", "type"]]
    t2["mid"] = t2.mid.str.strip()
    assert int((t2.audit_type == "T2").sum()) == 22
    assert int((t2.type == "B_ring").sum()) == 22
    t2m = set(t2.loc[t2.audit_type == "T2", "mid"])

    prev_map: dict[str, list[tuple[int, float]]] = {}
    for r in prev.itertuples(index=False):
        prev_map.setdefault(r.mid, []).append((int(r.i), float(r.full)))
    rec: dict = {"n_molecules": len(t2m), "fit_n": 0, "test_n": 0, "weight": weight}
    base_rr, ring_rr, prev_rr = [], [], []
    ring_fused, prev_fused = [], []
    top_base, top_ring, top_prev = [], [], []
    splits = []
    for mid, g in rows.groupby("mid", sort=False):
        if mid not in t2m:
            continue
        split = md5_split(mid)
        rec["fit_n" if split == 0 else "test_n"] += 1
        hits = np.flatnonzero(g.is_truth.to_numpy() == 1)
        t = int(hits[0]) if len(hits) else -1
        base = z(-g.final_rank.to_numpy(float))
        ring = z(ring_map[mid])
        old = np.array([x[1] for x in sorted(prev_map[mid])])
        assert len(old) == len(g)
        old = z(old)
        b = tie_rr(base, t)
        base_rr.append(b)
        ring_rr.append(tie_rr(ring, t))
        prev_rr.append(tie_rr(old, t))
        ring_fused.append(tie_rr(base + weight * ring, t))
        prev_fused.append(tie_rr(base + weight * old, t))
        top_base.append(unique_top1(base, t))
        top_ring.append(unique_top1(ring, t))
        top_prev.append(unique_top1(old, t))
        splits.append(split == 1)

    base_rr, ring_rr, prev_rr = map(np.asarray, (base_rr, ring_rr, prev_rr))
    ring_fused, prev_fused = map(np.asarray, (ring_fused, prev_fused))
    tmask = np.asarray(splits)
    rec.update({
        "base_mrr25": float(base_rr[tmask].mean()),
        "ring2_fused_mrr25": float(ring_fused[tmask].mean()),
        "cefps_fused_mrr25": float(prev_fused[tmask].mean()),
        "ring2_minus_base_test": float((ring_fused - base_rr)[tmask].mean()),
        "ring2_minus_base_ci95_test": ci95((ring_fused - base_rr)[tmask]),
        "ring2_minus_cefps_ci95_test": ci95((ring_fused - prev_fused)[tmask]),
        "ring2_minus_base_all": float((ring_fused - base_rr).mean()),
        "ring2_minus_base_ci95_all": ci95(ring_fused - base_rr),
        "standalone_ring2_mrr25_all": float(ring_rr.mean()),
        "standalone_cefps_mrr25_all": float(prev_rr.mean()),
        "standalone_base_mrr25_all": float(base_rr.mean()),
        "rank1_base": int(sum(top_base)), "rank1_ring2": int(sum(top_ring)),
        "rank1_cefps": int(sum(top_prev)),
        "rank1_wins_vs_base": int(sum(r and not b for b, r in zip(top_base, top_ring))),
        "rank1_losses_vs_base": int(sum(b and not r for b, r in zip(top_base, top_ring))),
    })
    return rec


def main() -> None:
    t0 = time.perf_counter()
    rows = load_rows()
    spectra, multi = load_queries(set(rows.mid))
    census = fragment_census(rows)
    scored = score_all(rows, spectra, workers=4)
    maps = scored["scores"]
    full = {m: x["score"] for m, x in maps.items()}
    cov = {m: x["coverage"] for m, x in maps.items()}
    path = {m: x["path"] for m, x in maps.items()}
    primary = arm(rows, full)
    prev = pd.read_parquet(PREV)
    result = {"n_molecules": 234, "n_rows": len(rows),
              "query_molecules": len(spectra),
              "multi_ce_n": int(sum(multi.values())),
              "split_counts": {"fit": sum(md5_split(m) == 0 for m in spectra),
                               "test": sum(md5_split(m) == 1 for m in spectra)},
              "runtime": scored["runtime"], "fragment_census": census,
              "arm": primary,
              "ablations": {"full": primary, "coverage_only": arm(rows, cov), "path_only": arm(rows, path)},
              "standalone": {"full": standalone(rows, full),
                             "coverage_only": standalone(rows, cov),
                             "path_only": standalone(rows, path)},
              "t2_ring_system": t2_block(rows, full, prev, primary["weight"]),
              "elapsed_wall_seconds": time.perf_counter() - t0,
              "method": {"fragments": "intact + 1-bond cuts + two-bond cuts in one SSSR ring or ring bond + exocyclic bond",
                         "frag_cap": FRAG_CAP,
                         "base": "z(-final_rank)", "tie_metric": "average reciprocal ranks over exact score ties",
                         "weight_grid": [-2.0, 2.0, 0.05], "workers": 4,
                         "signals": ["final_rank", "CE-FPS-ring2"],
                         "excluded_signals": ["gl", "ice"]}}
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("arm", "ablations", "standalone",
                                            "t2_ring_system", "runtime",
                                            "fragment_census", "split_counts")}, indent=2))


if __name__ == "__main__":
    main()
