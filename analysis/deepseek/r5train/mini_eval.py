"""Bench scoring + the required random-jitter control.

Usage: python mini_eval.py <scores_a.npz> <scores_b.npz> ...

Each npz holds v11_score (99 x 25) for one trained arm, produced by tiny_train.py.
Reports MRR@25, Top-1, the 100-draw x 8-lambda fit-selected jitter bar, and a
paired per-anchor comparison of the arms (rank win/loss).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

D = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\r5train\mini")
BENCH = np.load(D / "data" / "top25_mini.npz")
N, K = BENCH["top25_cids"].shape
print(f"bench: {N} held-out molecules x {K} candidates (truth at slot 0)", flush=True)


def mrr(s: np.ndarray):
    rank = 1 + (s[:, 1:] > s[:, :1]).sum(1)
    return np.where(rank <= 25, 1.0 / rank, 0.0), rank


rng0 = np.random.default_rng(7)
floor = np.array([mrr(rng0.normal(size=(N, K)))[0].mean() for _ in range(1000)])
print("random-permutation floor MRR@25 = %.4f  (2.5-97.5%%: %.4f-%.4f)"
      % (floor.mean(), *np.percentile(floor, [2.5, 97.5])), flush=True)

LAMBDAS = [0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]
res = {"bench": [int(N), int(K)], "random_floor": round(float(floor.mean()), 4), "arms": {}}
ranks = {}
for p in sys.argv[1:]:
    z = np.load(p)
    s = z["v11_score"].astype(np.float64)
    assert s.shape == (N, K), (p, s.shape)
    m, r = mrr(s)
    key = "K" + p.split("_k")[1].split("_")[0]
    rng = np.random.default_rng(20261214)
    grid = {}
    for lam in LAMBDAS:
        d = np.array([mrr(s + lam * s.std() * rng.normal(size=(N, K)))[0].mean()
                      for _ in range(100)])
        grid[lam] = [round(float(d.mean()), 4), round(float(d.max()), 4)]
    bl = max(grid, key=lambda k: grid[k][0])
    res["arms"][key] = {
        "mrr25": round(float(m.mean()), 4),
        "top1": round(float((r == 1).mean()), 4),
        "median_rank": float(np.median(r)),
        "score_sd": round(float(s.std()), 4),
        "jitter_grid_lambda_mean_max": {str(k): v for k, v in grid.items()},
        "jitter_best_lambda": bl,
        "jitter_bar_mean": grid[bl][0],
        "jitter_bar_max": grid[bl][1],
        "beats_jitter_by": round(float(m.mean()) - grid[bl][0], 4),
        "rank_histogram": {int(i): int(v) for i, v in zip(*np.unique(r, return_counts=True))},
    }
    ranks[key] = r
    print(f"{key}: MRR@25={m.mean():.4f} top1={(r==1).mean():.3f} "
          f"jitter bar={grid[bl][0]:.4f} (lam={bl}) gain over jitter={m.mean()-grid[bl][0]:+.4f}", flush=True)

if len(ranks) == 2:
    (ka, ra), (kb, rb) = list(ranks.items())
    res["paired"] = {f"{kb}_better_rank": int((rb < ra).sum()),
                     f"{ka}_better_rank": int((ra < rb).sum()),
                     "ties": int((ra == rb).sum()),
                     "mean_rank_delta_%s_minus_%s" % (kb, ka): round(float(rb.mean() - ra.mean()), 3)}
    print(json.dumps(res["paired"], indent=2), flush=True)

(D / "tiny_eval.json").write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2), flush=True)
