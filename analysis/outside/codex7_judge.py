"""codex_iso4-style judge for the v69 max-tautomer scores."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]


def split(mid):
    return int(hashlib.md5(str(mid).encode()).hexdigest()[-2:], 16) % 2


def z(x):
    x = np.asarray(x, float); s = x.std()
    return (x - x.mean()) / s if s > 1e-12 else np.zeros_like(x)


def rr(s, truth, k=25):
    if truth < 0 or truth >= len(s): return 0.0
    s = np.asarray(s, float); v = s[truth]
    hi = int(np.sum(s > v + 1e-12)); eq = int(np.sum(np.isclose(s, v, rtol=0, atol=1e-12)))
    if hi >= k: return 0.0
    return float(np.mean([1.0 / r for r in range(hi + 1, min(k, hi + eq) + 1)]))


def top1(s, truth):
    if truth < 0: return False
    v = float(s[truth])
    return bool(np.isclose(v, np.max(s), rtol=0, atol=1e-12) and np.sum(np.isclose(s, v, rtol=0, atol=1e-12)) == 1)


def ci(x):
    x = np.asarray(x, float); rng = np.random.default_rng(0)
    ix = rng.integers(0, len(x), size=(10000, len(x)))
    m = x[ix].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def arm(recs, w):
    base = np.asarray([rr(b, t) for _, t, b, d in recs])
    new = np.asarray([rr(b + w * d, t) for _, t, b, d in recs])
    delta = new - base
    bt = [top1(b, t) for _, t, b, d in recs]
    nt = [top1(b + w * d, t) for _, t, b, d in recs]
    return {"n": len(recs), "base_mrr25": float(base.mean()), "test_mrr25": float(new.mean()),
            "delta_mrr25": float(delta.mean()), "delta_ci95": ci(delta),
            "rank1_wins": int(sum(n and not b for n, b in zip(nt, bt))),
            "rank1_losses": int(sum(b and not n for n, b in zip(nt, bt))),
            "rank1_ties": int(sum(n == b for n, b in zip(nt, bt)))}


def main():
    d = pd.read_parquet(ROOT / "analysis/outside/codex7_scores.parquet")
    recs = []
    gaps = []
    for mid, g in d.groupby("mid", sort=False):
        g = g.sort_values("final_rank", kind="stable")
        truth = np.flatnonzero(g.is_truth.to_numpy() == 1)
        t = int(truth[0]) if len(truth) else -1
        b = z(-g.final_rank.to_numpy(float))
        s = z(g.score_original.to_numpy(float))
        mx = z(g.score_max.to_numpy(float))
        order = np.argsort(-g.score_original.to_numpy(float), kind="stable")
        raw = g.score_original.to_numpy(float)
        gaps.append(float(raw[order[0]] - raw[order[1]]))
        recs.append((str(mid), t, b, mx))
    fit = [x for x in recs if split(x[0]) == 0]; test = [x for x in recs if split(x[0]) == 1]
    grid = np.arange(-2.0, 2.0001, 0.05)
    fit_scores = [float(np.mean([rr(b + w * d, t) for _, t, b, d in fit])) for w in grid]
    best = max(range(len(grid)), key=lambda i: (fit_scores[i], -abs(grid[i]), -grid[i]))
    w = float(grid[best])
    result = {
        "scorer": "sanpier/casmi-spectrum-model-v1 best_validation_model.pt; local CPU",
        "n_molecules": int(len(recs)), "n_candidates": int(len(d)), "tautomer_limit": 5,
        "spread": {"mean": float(d.score_range.mean()), "median": float(d.score_range.median()),
                   "nonzero_candidates": int((d.score_range > 1e-12).sum()), "max": float(d.score_range.max()),
                   "mean_rank1_rank2_gap": float(np.mean(gaps)), "median_rank1_rank2_gap": float(np.median(gaps)),
                   "positive_gap_fraction": float(np.mean(np.asarray(gaps) > 1e-12)),
                   "mean_spread_over_mean_gap": float(d.score_range.mean() / np.mean(gaps))},
        "method": {"base": "z(-final_rank)", "candidate_signal": "z(max score over drawn form plus up to 5 RDKit tautomers)",
                   "weight_grid": "-2.00..2.00 step 0.05", "split": "md5(mid) last byte % 2", "bootstrap": "10000 paired molecule resamples, seed 0"},
        "fit": {"n": len(fit), "weight": w, "mrr25": fit_scores[best]},
        "test": arm(test, w),
    }
    (ROOT / "analysis/outside/codex7_judge_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__": main()
