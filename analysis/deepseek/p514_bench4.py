"""Which regime: both-scorers-agree flips (max lam <= 1) vs one-scorer-veto flips (max lam > 1).

Leak-free on the isomer bench, proxy candidate list (pop order over the PubChem tier).
The 2-member arithmetic is exact: for a 2-member same-formula group with base z = +-0.7071,
  difference = 1.4142 * (1 - sum_k lam_k * s_k),  s_k = +1 if scorer k agrees with the current order,
so a pair flips iff  sum(lam_k * s_k) > 1.  Both oppose -> need sum(lam) > 1.
One opposes    -> need that single lam > 1.
"""
import sys
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sys.path.insert(0, str(ROOT / "analysis" / "deepseek"))
sys.path.insert(0, str(ROOT / "ext" / "ahmedberatozer__casmi26-glacier"))
import gl_fuse  # noqa: E402
from p514_bench2 import build  # noqa: E402

REG = [
    ("kz        .5/.5    sum 1.0  (no flips)", (0.5, 0.5)),
    ("both-agree .65/.65 sum 1.3", (0.65, 0.65)),
    ("both-agree .75/.75 sum 1.5", (0.75, 0.75)),
    ("both-agree 1.0/1.0 sum 2.0", (1.0, 1.0)),
    ("ICE veto  1.25/.5  sum 1.75", (1.25, 0.5)),
    ("ICE veto  1.5/.5   sum 2.0", (1.5, 0.5)),
    ("GL veto   .5/1.25  sum 1.75", (0.5, 1.25)),
    ("both veto 1.25/1.25 sum 2.5", (1.25, 1.25)),
]


def main():
    mols = build(25)
    for name, lam in REG:
        tot, n1, up, dn = 0.0, 0, 0, 0
        for m in mols:
            n = len(m["smis"])
            b = [1.0 / (i + 1) for i in range(n)]
            cols = [m["sc"]["glacier"], m["sc"]["metfrag"]]
            o = gl_fuse.rerank_multi(m["smis"], None, b, m["fms"], cols, list(lam), top_n=n, min_covered=2)
            t = m["truth"]
            if t < n:
                tot += 1.0 / (o.index(t) + 1)
            n1 += int(o[0] == t)
            up += int(o[0] == t and t != 0)
            dn += int(o[0] != t and t == 0)
        print(f"  {name:34s} MRR@25 {tot / len(mols):.4f}  rank1 {n1}  (+{up}/-{dn})")


if __name__ == "__main__":
    main()
