"""Verify the an_main.md table numbers against the saved bench JSON."""
import json
from pathlib import Path

import numpy as np

OUT = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\anmain")
J = json.loads((OUT / "an_main_bench.json").read_text(encoding="utf-8"))


def mrr(r):
    r = np.asarray(r, float)
    return np.where((r > 0) & (r <= 25), 1.0 / np.maximum(r, 1), 0.0)


for base, block in J.items():
    print(f"== {base}: n {block['n']}  base MRR {block['base_mrr']:.4f}  buckets {block['base_buckets']}")
    arms = block["arms"]
    ref = arms["N-1c lam 0.35 (shipped)"]["ranks"]
    rm = mrr(ref).mean()
    for name, d in arms.items():
        r = np.array(d["ranks"])
        m = mrr(r).mean()
        delta = m - rm
        t5 = np.mean((r >= 1) & (r <= 5))
        print(f"  {name:30s} mrr {m:.4f}  d {delta:+.4f}  top5 {t5:.3f}  json_mrr {d['mrr']:.4f}")
    # full vs 2-5 windows differ how many lists?
    for mu in (0.05, 0.1, 0.15, 0.25, 0.5, 1.0):
        a = arms[f"lam .35 + {mu}*A (full)"]["ranks"]
        b = arms[f"lam .35 + {mu}*A (ranks 2-5)"]["ranks"]
        same = sum(1 for x, y in zip(a, b) if x == y)
        print(f"  mu {mu}: full vs 2-5 identical lists {same}/{len(a)}")
