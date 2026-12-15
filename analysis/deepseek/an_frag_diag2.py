"""Warm diagnostics for an_frag.md: does fragment voting help anywhere (by explained share, by anchor count)?"""
import json
from pathlib import Path

import numpy as np

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")


def load(name):
    return json.loads((W / name).read_text(encoding="utf-8"))["rows"]


def mrr(ranks):
    out = []
    for r in ranks:
        out.append(1.0 / (2 * r) if (r is not None and r <= 5) else 0.0)
    return float(np.mean(out))


def rank(r, c):
    v = r.get(c)
    return 10 ** 9 if v is None else int(v)


def bucket(rows, key, edges, arms=("amean", "frag_mean", "hybrid")):
    print(f"\nby {key}: edges {edges}")
    print(f"{'bucket':>14s} {'n':>4s} " + " ".join(f"{a:>9s}" for a in arms))
    for lo, hi in zip(edges[:-1], edges[1:]):
        sub = [r for r in rows if lo <= r.get(key, 0.0) < hi]
        if not sub:
            continue
        vals = [mrr([rank(r, f"rank_m5_{a}") for r in sub]) for a in arms]
        print(f"{lo:6.2f}-{hi:6.2f} {len(sub):4d} " + " ".join(f"{v:9.4f}" for v in vals))


for name in ("an_frag_warm2.json",):
    rows = load(name)
    print("=" * 70)
    print(name, len(rows), "tasks")
    bucket(rows, "expl_frac", [0.0, 0.2, 0.4, 0.6, 0.8, 1.01])
    bucket(rows, "n_frag", [0, 1, 10, 20, 40])
    # oracle: fragment arm attempted at a lower lambda than deployed
    for lam, arm in (("m1", "frag_mean"), ("m1", "hybrid"), ("m2", "hybrid")):
        pass
    print("\nrank_m5 arm levels (deployed point):",
          {a: round(mrr([rank(r, f'rank_m5_{a}') for r in rows]), 5)
           for a in ("amean", "amax", "frag_mean", "frag_max", "frag_cov", "gate", "hybrid")})
    print("fragment-only (no fuse):",
          {a: round(mrr([rank(r, f'rank_{a}') for r in rows]), 5)
           for a in ("amean", "frag_mean", "frag_max", "hybrid")})
