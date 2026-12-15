"""Dump every an_main bench arm with its paired-bootstrap CI, in md table order."""
import json
from pathlib import Path

import numpy as np

OUT = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\anmain")
J = json.loads((OUT / "an_main_bench.json").read_text(encoding="utf-8"))
Q = 0.4 * 796 / 897
NBOOT, SEED = 4000, 17


def mrr(r):
    r = np.asarray(r, float)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


for base, block in J.items():
    n = block["n"]
    arms = block["arms"]
    ref = arms["N-1c lam 0.35 (shipped)"]["ranks"]
    rm = mrr(ref)
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, n, size=(NBOOT, n))
    print(f"\n== {base}  n {n}  base MRR {block['base_mrr']:.4f}  buckets {block['base_buckets']}")
    for name, d in arms.items():
        r = np.asarray(d["ranks"], float)
        m = mrr(r)
        dd = m.mean() - rm.mean()
        boot = m[draws].mean(1) - rm[draws].mean(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        sh = np.asarray(ref, float)
        into = int(np.sum((r >= 2) & (r <= 5) & ~((sh >= 2) & (sh <= 5))))
        out = int(np.sum(~((r >= 2) & (r <= 5)) & (sh >= 2) & (sh <= 5)))
        better = int(np.sum((r > 0) & (sh > 0) & (r < sh)))
        worse = int(np.sum((r > 0) & (sh > 0) & (r > sh)))
        print(f"  {name:31s} MRR {m.mean():.4f}  d {dd:+.4f} [{lo:+.4f},{hi:+.4f}]"
              f"  board {Q * dd:+.4f}  top1 {np.mean(r == 1):.3f}  top5 {np.mean((r >= 1) & (r <= 5)):.3f}"
              f"  into {into} out {out} better {better} worse {worse}")
