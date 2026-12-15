"""Shipped-cell-vs-base delta + CI, both bases (deterministic replay of the bench)."""
import json
from pathlib import Path

import numpy as np

import an_main_bench as mb

OUT = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\anmain")
J = json.loads((OUT / "an_main_bench.json").read_text(encoding="utf-8"))


def mrr(r):
    r = np.asarray(r, float)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


for base, block in J.items():
    rng = np.random.default_rng(17)
    n = block["n"]
    mols = mb.build_lists(base)
    base_ranks = np.array([mb.rank_of(m["cands"], m["truth"]) for m in mols])
    shipped = np.array(block["arms"]["N-1c lam 0.35 (shipped)"]["ranks"])
    draws = rng.integers(0, n, size=(4000, n))
    d = mrr(shipped)[draws].mean(1) - mrr(base_ranks)[draws].mean(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    print(f"{base}: shipped vs base {mrr(shipped).mean() - mrr(base_ranks).mean():+.4f}"
          f" [{lo:+.4f},{hi:+.4f}]  board {0.4 * 796 / 897 * (mrr(shipped).mean() - mrr(base_ranks).mean()):+.4f}")
