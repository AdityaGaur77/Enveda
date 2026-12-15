"""Fill the gap: lambda pairs in kz's exact [ice, gl] order, with the same two score columns.

The bench's other scripts pass `[glacier, metfrag]` (GLACIER first) while kz passes `[ice, gl]`, so here the
columns are passed in kz's order to make the labels literal. Sanity rows re-derive known numbers:
  [0.45, 0.85] -> 0.6091, [0.5, 1.0] -> 0.6163, [0.5, 1.25] -> 0.6238, [1.25, 0.5] -> 0.5954.
"""
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis" / "deepseek"))
sys.path.insert(0, str(ROOT / "ext" / "ahmedberatozer__casmi26-glacier"))
import gl_fuse  # noqa: E402
from p514_bench2 import build  # noqa: E402

REG = [
    ("kz        [0.5, 0.5]  ", (0.5, 0.5)),
    ("GL-heavy  [0.45, 0.85]", (0.45, 0.85)),
    ("GL-heavy  [0.5, 0.85] ", (0.5, 0.85)),
    ("GL-heavy  [0.5, 1.0]  ", (0.5, 1.0)),
    ("GL-heavy  [0.5, 1.25] ", (0.5, 1.25)),
    ("GL-heavy  [0.5, 1.5]  ", (0.5, 1.5)),
    ("ICE-heavy [1.25, 0.5] ", (1.25, 0.5)),
    ("ICE-heavy [1.0, 0.5]  ", (1.0, 0.5)),
]


def main():
    mols = build(25)
    base = None
    for name, lam in REG:
        tot, n1, up, dn = 0.0, 0, 0, 0
        for m in mols:
            n = len(m["smis"])
            b = [1.0 / (i + 1) for i in range(n)]
            cols = [m["sc"]["metfrag"], m["sc"]["glacier"]]  # kz order: [ice, gl]
            o = gl_fuse.rerank_multi(m["smis"], None, b, m["fms"], cols, list(lam), top_n=n, min_covered=2)
            t = m["truth"]
            if t < n:
                tot += 1.0 / (o.index(t) + 1)
            n1 += int(o[0] == t)
            up += int(o[0] == t and t != 0)
            dn += int(o[0] != t and t == 0)
        mrr = tot / len(mols)
        base = mrr if base is None else base
        print(f"  {name}  MRR@25 {mrr:.4f}  ({mrr - base:+.4f})  rank1 {n1}  (+{up}/-{dn})")


if __name__ == "__main__":
    main()
