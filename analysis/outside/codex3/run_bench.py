"""Evaluate the collision-energy fragmentation-path discriminator on bench_npc."""
from __future__ import annotations

import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path("C:/Users/adity/Downloads/Enveda")
sys.path.insert(0, str(ROOT / "analysis/outside/codex3"))
from cascade_discriminator import score_row  # noqa: E402

BENCH = ROOT / "work/r1bench/bench_npc.json"
NEURAL = ROOT / "work/r1bench/scores_neural_best_validation_model_npc.json"
OUT = ROOT / "analysis/outside/codex3/results.json"


def split(mid):
    return int(hashlib.md5(mid.encode()).hexdigest()[-2:], 16) % 2


def rank_metrics(scores, truth_idx):
    order = np.argsort(-np.asarray(scores), kind="stable")
    rank = int(np.flatnonzero(order == truth_idx)[0]) + 1
    return rank, (1.0 / rank if rank <= 25 else 0.0)


def z(x):
    x = np.asarray(x, dtype=float)
    sd = float(x.std())
    return (x - float(x.mean())) / sd if sd > 1e-12 else np.zeros_like(x)


def bootstrap_ci(delta, seed=0, nboot=10000):
    delta = np.asarray(delta, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(nboot, len(delta)))
    bs = delta[idx].mean(axis=1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def main():
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    neural = json.loads(NEURAL.read_text(encoding="utf-8"))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    # The managed Windows runtime blocks multiprocessing pipes.  Threads keep
    # this CPU-only and share the structure cache; RDKit/NumPy release the GIL
    # in their heavier operations.
    with ThreadPoolExecutor(max_workers=max(1, min(8, os.cpu_count() or 1))) as ex:
        disc = list(ex.map(score_row, bench, chunksize=4))

    rows = []
    for row, ds in zip(bench, disc):
        keys = [c["key"] for c in row["cands"]]
        ns = neural.get(row["mid"], {})
        # The first neural field is the deployed validation-model score.
        raw = [float(ns.get(k, [float("-inf")])[0]) for k in keys]
        truth = int(np.flatnonzero([c.get("truth", False) for c in row["cands"]])[0])
        dr, dm = rank_metrics(ds, truth)
        nr, nm = rank_metrics(raw, truth)
        rows.append({"mid": row["mid"], "split": split(row["mid"]),
                     "truth": truth, "neural": raw, "disc": ds,
                     "neural_rank": nr, "disc_rank": dr,
                     "neural_rr": nm, "disc_rr": dm})

    all_disc = np.array([r["disc_rr"] for r in rows])
    all_disc_rank1 = np.array([r["disc_rank"] == 1 for r in rows])
    fit = [r for r in rows if r["split"] == 0]
    test = [r for r in rows if r["split"] == 1]
    grid = np.arange(-2.0, 2.0001, 0.05)
    fit_scores = []
    for w in grid:
        vals = []
        for r in fit:
            fs = z(r["neural"]) + w * z(r["disc"])
            vals.append(rank_metrics(fs, r["truth"])[1])
        fit_scores.append(float(np.mean(vals)))
    # Maximize fit MRR; deterministic tie-break toward the smallest absolute
    # weight, then the lower signed weight.
    best_i = max(range(len(grid)), key=lambda i: (fit_scores[i], -abs(grid[i]), -grid[i]))
    weight = float(grid[best_i])
    deltas, fused_rr, neural_rr = [], [], []
    wins = losses = 0
    for r in test:
        fs = z(r["neural"]) + weight * z(r["disc"])
        frank, frr = rank_metrics(fs, r["truth"])
        nr, nrr = rank_metrics(r["neural"], r["truth"])
        fused_rr.append(frr); neural_rr.append(nrr); deltas.append(frr - nrr)
        if frank == 1 and nr != 1:
            wins += 1
        elif frank != 1 and nr == 1:
            losses += 1
    result = {
        "method": "collision-energy fragmentation-path score",
        "n": len(rows), "n_fit": len(fit), "n_test": len(test),
        "fixed_config": {"tol_da": 0.005, "max_bond_cuts": 1, "max_peaks": 45,
                         "coverage_weight": 0.35, "path_weight": 0.65},
        "discriminator": {"top1_rate": float(np.mean(all_disc_rank1)),
                          "mrr25": float(np.mean(all_disc))},
        "neural_test": {"top1_rate": float(np.mean([r["neural_rank"] == 1 for r in test])),
                        "mrr25": float(np.mean([r["neural_rr"] for r in test]))},
        "fit": {"weight_grid": [float(x) for x in grid], "mrr_grid": fit_scores,
                "frozen_weight": weight, "best_fit_mrr": fit_scores[best_i]},
        "test": {"fused_top1_rate": float(np.mean([rank_metrics(z(r["neural"]) + weight * z(r["disc"]), r["truth"])[0] == 1 for r in test])),
                 "fused_mrr25": float(np.mean(fused_rr)),
                 "neural_mrr25": float(np.mean(neural_rr)),
                 "delta_mrr25": float(np.mean(deltas)),
                 "delta_ci95": bootstrap_ci(deltas), "rank1_wins": wins,
                 "rank1_losses": losses},
        "rows": rows,
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("n", "n_fit", "n_test", "discriminator", "fit", "test")}, indent=2))


if __name__ == "__main__":
    main()
