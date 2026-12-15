"""Split-direction + window sweep on the same leak-free isomer bench (proxy candidate list)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis" / "deepseek"))
sys.path.insert(0, str(ROOT / "ext" / "ahmedberatozer__casmi26-glacier"))
import gl_fuse  # noqa: E402
from p514_bench2 import build  # noqa: E402

V = [
    ("kz  .5/.5  t25", 25, (0.5, 0.5)),
    ("gl-heavy .45/.85 t25", 25, (0.45, 0.85)),
    ("balanced .65/.65 t25", 25, (0.65, 0.65)),
    ("ice-heavy .85/.45 t25", 25, (0.85, 0.45)),
    ("gl-heavy .5/1.0 t25", 25, (0.5, 1.0)),
    ("ice-heavy 1.0/.5 t25", 25, (1.0, 0.5)),
    ("kz  .5/.5  t40", 40, (0.5, 0.5)),
    ("bal .65/.65 t40", 40, (0.65, 0.65)),
]


def main():
    cache = {}
    for name, topn, lam in V:
        if topn not in cache:
            cache[topn] = build(topn)
        mols = cache[topn]
        tot, n1, up, dn = 0.0, 0, 0, 0
        for m in mols:
            n = len(m["smis"])
            b = [1.0 / (i + 1) for i in range(n)]
            cols = [m["sc"]["glacier"], m["sc"]["metfrag"]]
            order = gl_fuse.rerank_multi(m["smis"], None, b, m["fms"], cols, list(lam), top_n=n, min_covered=2)
            t = m["truth"]
            if t < n:
                tot += 1.0 / (order.index(t) + 1)
            n1 += int(order[0] == t)
            up += int(order[0] == t and t != 0)
            dn += int(order[0] != t and t == 0)
        print(f"  {name:26s} n={len(mols)} MRR@25 {tot / len(mols):.4f}  rank1 {n1}  (+{up}/-{dn})")


if __name__ == "__main__":
    main()
