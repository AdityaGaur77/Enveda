"""Arm comparison + the project's required random-jitter control.

Protocol (BRIEF_1208 section CONTROL):
  * slates split into md5 fit / test halves
  * lambda grid x 100 random-jitter draws, draw-set selected on the FIT half only
  * an arm must beat that fit-selected bar on the TEST half
  * bootstrap CI on the paired MRR difference, plus rank-1 win/loss

Usage: python mini_compare.py mini/out_k6/v11_*_s6.npz mini/out_k25/v11_*_s6.npz
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

D = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\r5train\mini")
z0 = np.load(D / "data" / "top25_mini.npz")
VAL = z0["val_mids"]
N, K = z0["top25_cids"].shape


def half(mid: int) -> int:
    return int(hashlib.md5(str(int(mid)).encode()).hexdigest(), 16) % 2


H = np.array([half(m) for m in VAL])
fit_ix, test_ix = np.flatnonzero(H == 0), np.flatnonzero(H == 1)


def rr(s):
    r = 1 + (s[:, 1:] > s[:, :1]).sum(1)
    return np.where(r <= K, 1.0 / r, 0.0), r


def mrr(s, ix):
    return float(rr(s)[0][ix].mean())


def jitter_bar(s, ix, lambdas=(0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0), draws=100, seed=20261214):
    """Fit the lambda on `ix` (100 draws each), return full grid + best lambda."""
    rng = np.random.default_rng(seed)
    sd = float(s.std())
    grid = {}
    for lam in lambdas:
        v = [mrr(s + lam * sd * rng.normal(size=s.shape), ix) for _ in range(draws)]
        grid[lam] = (float(np.mean(v)), float(np.max(v)))
    best = max(grid, key=lambda k: grid[k][0])
    return grid, best


out = {"bench": [int(N), int(K)], "fit_slates": int(len(fit_ix)), "test_slates": int(len(test_ix)),
       "arms": {}}
sc = {}
for p in sys.argv[1:]:
    z = np.load(p)
    s = z["v11_score"].astype(np.float64)
    tag = Path(p).parent.name
    grid_fit, lam = jitter_bar(s, fit_ix, seed=20261214)
    bar_test_mean = mrr(s + lam * float(s.std()) * np.random.default_rng(99).normal(size=s.shape), test_ix)
    # 100 fresh draws at the fit-selected lambda, evaluated on the untouched test half
    rng = np.random.default_rng(4242)
    bar_test = np.array([mrr(s + lam * float(s.std()) * rng.normal(size=s.shape), test_ix)
                         for _ in range(100)])
    rec = {
        "mrr25_all": round(mrr(s, np.arange(N)), 4),
        "mrr25_fit": round(mrr(s, fit_ix), 4),
        "mrr25_test": round(mrr(s, test_ix), 4),
        "top1_test": round(float((rr(s)[1][test_ix] == 1).mean()), 4),
        "score_sd": round(float(s.std()), 4),
        "jitter_lambda_fit_selected": lam,
        "jitter_fit_grid_mean": {str(k): round(v[0], 4) for k, v in grid_fit.items()},
        "jitter_test_bar_mean": round(float(bar_test.mean()), 4),
        "jitter_test_bar_max": round(float(bar_test.max()), 4),
        "test_minus_jitter_bar": round(mrr(s, test_ix) - float(bar_test.mean()), 4),
    }
    out["arms"][tag] = rec
    sc[tag] = s
    print(f"{tag}: all={rec['mrr25_all']:.4f} fit={rec['mrr25_fit']:.4f} test={rec['mrr25_test']:.4f} "
          f"jitter(lam={lam}) test bar={rec['jitter_test_bar_mean']:.4f} "
          f"-> {rec['test_minus_jitter_bar']:+.4f}", flush=True)

if len(sc) == 2:
    (ta, a), (tb, b) = list(sc.items())
    ra, rb = rr(a)[1], rr(b)[1]
    d = rr(a)[0] - rr(b)[0]
    rng = np.random.default_rng(11)
    bs = d[rng.integers(0, N, size=(20000, N))].mean(1)

    # What does a SECOND V11-class member buy? z-average (the fusion's usable form).
    def z(x):
        return (x - x.mean()) / (x.std() + 1e-9)
    ens = z(a) + z(b)
    r_ens = rr(ens)[1]
    # rank agreement between two independent retrains of the same recipe
    from scipy.stats import spearmanr  # optional
    try:
        rho = float(np.mean([spearmanr(a[i], b[i]).statistic for i in range(N)]))
    except Exception:
        rho = float("nan")

    out["paired"] = {
        "a": ta, "b": tb,
        "delta_all": round(float(rr(a)[0].mean() - rr(b)[0].mean()), 4),
        "delta_test": round(mrr(a, test_ix) - mrr(b, test_ix), 4),
        "boot95_all": [round(float(np.percentile(bs, 2.5)), 4),
                       round(float(np.percentile(bs, 97.5)), 4)],
        f"rank1_{ta}_wins": int((ra < rb).sum()), f"rank1_{tb}_wins": int((rb < ra).sum()),
        "ties": int((ra == rb).sum()),
        "mean_rank_delta": round(float(rb.mean() - ra.mean()), 3),
        "two_member_zavg_mrr25": round(float(rr(ens)[0].mean()), 4),
        "best_single_mrr25": round(float(max(rr(a)[0].mean(), rr(b)[0].mean())), 4),
        "two_member_minus_best": round(float(rr(ens)[0].mean()
                                            - max(rr(a)[0].mean(), rr(b)[0].mean())), 4),
        "within_slate_spearman_between_arms": round(rho, 3),
    }
    print(json.dumps(out["paired"], indent=2), flush=True)

(Path(__file__).parent / "compare.json").write_text(json.dumps(out, indent=2))
