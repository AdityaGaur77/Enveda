"""CE-FPS audit on the real v69-fair top-25 lists."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/outside/codex3"))
from cascade_discriminator import score_candidate_components  # noqa: E402

OUT = ROOT / "analysis/outside/codex4_results.json"
PANEL = ROOT / "analysis/outside/rebuilt_queries"


def md5_split(mid: str) -> int:
    return int(hashlib.md5(mid.encode()).hexdigest()[-2:], 16) % 2


def z(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    s = float(x.std())
    return (x - float(x.mean())) / s if s > 1e-12 else np.zeros_like(x)


def tie_rr(scores: np.ndarray, truth: int, k: int = 25) -> float:
    """Tie-averaged reciprocal rank, with zero when truth is below k."""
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
        p = ROOT / f"work/out_v69-fair{fair}/rank_rows.parquet"
        d = pd.read_parquet(p)
        d["fair"] = fair
        rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    assert d.mid.nunique() == 234 and d.groupby("mid").is_truth.sum().eq(1).all()
    # Shipped order is final_rank; stable order preserves the actual row order
    # for the few sentinel/tied ranks.
    d = d.sort_values(["mid", "final_rank"], kind="stable")
    d = d.groupby("mid", sort=False, group_keys=False).head(25).copy()
    assert d.mid.nunique() == 234 and len(d) == 5826
    assert int(d.groupby("mid").is_truth.sum().eq(1).sum()) == 230
    return d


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


def score_all(rows: pd.DataFrame, spectra: dict[str, list[dict]], workers: int = 4) -> tuple[pd.DataFrame, dict]:
    groups = [(mid, g.copy()) for mid, g in rows.groupby("mid", sort=False)]

    def one(item):
        mid, g = item
        t0 = time.perf_counter()
        comps = [score_candidate_components(spectra[mid], smi) for smi in g.smiles]
        return mid, np.array([c["score"] for c in comps]), np.array([c["coverage"] for c in comps]), np.array([c["path"] for c in comps]), time.perf_counter() - t0

    with ThreadPoolExecutor(max_workers=workers) as ex:
        out = list(ex.map(one, groups))
    by_mid = {mid: (full, cov, path) for mid, full, cov, path, _ in out}
    elapsed = np.array([x[4] for x in out], dtype=float)
    runtime = {"workers": workers, "molecules": len(out), "candidates": int(len(rows)),
               "wall_seconds": None, "aggregate_seconds": float(elapsed.sum()),
               "mean_cpu_seconds_per_molecule": float(elapsed.mean()),
               "median_cpu_seconds_per_molecule": float(np.median(elapsed)),
               "p90_cpu_seconds_per_molecule": float(np.percentile(elapsed, 90))}
    score_rows = []
    for mid, g in rows.groupby("mid", sort=False):
        full, cov, path, = by_mid[mid]
        for i, (_, r) in enumerate(g.iterrows()):
            score_rows.append({"mid": mid, "i": i, "final_rank": int(r.final_rank),
                               "fused_score": float(r.fused_score), "is_truth": int(r.is_truth),
                               "full": float(full[i]), "coverage": float(cov[i]), "path": float(path[i])})
    pd.DataFrame(score_rows).to_parquet(ROOT / "analysis/outside/codex4_scores.parquet", index=False)
    return rows, {"scores": by_mid, "runtime": runtime}


def arm(rows: pd.DataFrame, score_map: dict[str, np.ndarray], base_kind: str = "final_rank") -> dict:
    recs = []
    for mid, g in rows.groupby("mid", sort=False):
        hits = np.flatnonzero(g.is_truth.to_numpy() == 1)
        truth = int(hits[0]) if len(hits) else -1
        base_raw = -g.final_rank.to_numpy(float) if base_kind == "final_rank" else g.fused_score.to_numpy(float)
        disc = score_map[mid]
        base = z(base_raw)
        ds = z(disc)
        recs.append((mid, truth, base, ds))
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
    wins = sum(f and not b for f, b in zip(fused_top, base_top))
    losses = sum(b and not f for f, b in zip(fused_top, base_top))
    return {"weight": w, "fit_n": len(fit), "test_n": len(test),
            "fit_mrr25": fit_mrr[best], "test_mrr25": float(fused_rr.mean()),
            "base_test_mrr25": float(base_rr.mean()), "delta_mrr25": float((fused_rr - base_rr).mean()),
            "delta_ci95": ci95(fused_rr - base_rr), "rank1_wins": int(wins),
            "rank1_losses": int(losses), "rank1_ties_base": int(len(test) - sum(base_top)),
            "rank1_ties_fused": int(len(test) - sum(fused_top))}


def standalone(rows: pd.DataFrame, score_map: dict[str, np.ndarray]) -> dict:
    rr, top = [], []
    for mid, g in rows.groupby("mid", sort=False):
        hits = np.flatnonzero(g.is_truth.to_numpy() == 1)
        t = int(hits[0]) if len(hits) else -1
        s = score_map[mid]
        rr.append(tie_rr(s, t)); top.append(unique_top1(s, t))
    return {"mrr25": float(np.mean(rr)), "top1_unique": int(sum(top)), "n": len(rr)}


def subgroup(rows: pd.DataFrame, score_map: dict[str, np.ndarray], multi: dict[str, bool], weight: float) -> dict:
    out = {}
    for label, pred in [("multi_ce", True), ("single_ce", False)]:
        deltas = []
        for mid, g in rows.groupby("mid", sort=False):
            if multi[mid] != pred or md5_split(mid) != 1:
                continue
            hits = np.flatnonzero(g.is_truth.to_numpy() == 1)
            t = int(hits[0]) if len(hits) else -1
            b = z(-g.final_rank.to_numpy(float)); d = z(score_map[mid])
            deltas.append(tie_rr(b + weight * d, t) - tie_rr(b, t))
        a = np.asarray(deltas, float)
        out[label] = {"n": int(len(a)), "delta_mrr25": float(a.mean()) if len(a) else None,
                      "delta_ci95": ci95(a) if len(a) else None}
    return out


def main() -> None:
    t0 = time.perf_counter()
    rows = load_rows()
    spectra, multi = load_queries(set(rows.mid))
    _, scored = score_all(rows, spectra, workers=4)
    maps = scored["scores"]
    full = {m: x[0] for m, x in maps.items()}
    cov = {m: x[1] for m, x in maps.items()}
    path = {m: x[2] for m, x in maps.items()}
    result = {"n_molecules": 234, "n_rows": len(rows),
              "query_molecules": len(spectra), "multi_ce_n": int(sum(multi.values())),
              "split_counts": {"fit": sum(md5_split(m) == 0 for m in spectra),
                               "test": sum(md5_split(m) == 1 for m in spectra)},
              "runtime": scored["runtime"],
              "arm": arm(rows, full),
              "arm_fused_score": arm(rows, full, base_kind="fused_score"),
              "ablations": {"full": arm(rows, full), "coverage_only": arm(rows, cov), "path_only": arm(rows, path)},
              "standalone": {"full": standalone(rows, full), "coverage_only": standalone(rows, cov), "path_only": standalone(rows, path)},
              "ce_split": subgroup(rows, full, multi, arm(rows, full)["weight"]),
              "elapsed_wall_seconds": time.perf_counter() - t0,
              "method": {"base": "z(-final_rank)", "tie_metric": "average reciprocal ranks over exact score ties",
                         "weight_grid": [-2.0, 2.0, 0.05], "workers": 4,
                         "signals": ["final_rank", "CE-FPS"], "excluded_signals": ["gl", "ice"]}}
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("arm", "ablations", "standalone", "ce_split", "runtime", "split_counts")}, indent=2))


if __name__ == "__main__":
    main()
