"""T12_NEG step 1: how p531r2w sees negative-mode-only lists on r5 clean, and arm-a behaviour."""
import sys, json
from pathlib import Path
from collections import Counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/deepseek"))
import n1_leakfree as n

c41 = n.load_c41()
Q, spectra = n.load_lists(c41, "san")
n.prepare_votes(Q, c41)
Qp, _ = n.load_lists(c41, "nnpop")
n.prepare_votes(Qp, c41)
assert [d["qk"] for d in Q] == [d["qk"] for d in Qp]
byp = {d["qk"]: d for d in Qp}

neg = [d for d in Q if not d["weak"]]
pos = [d for d in Q if d["weak"]]
print("n", len(Q), "neg-only", len(neg), "pos-mode", len(pos))
print("adducts of neg-only:", Counter(tuple(sorted(set(spectra[d["qk"]].adduct.astype(str)))) for d in neg))

def mrr(rows):
    return sum((1.0 / d["t"] if 1 <= d["t"] <= 25 else 0.0) for d in rows) / max(len(rows), 1)

def hist(rows):
    return dict(Counter(("r1" if d["t"] == 1 else "r2" if d["t"] == 2 else "r3-5" if 3 <= d["t"] <= 5
                         else "r6-25" if 6 <= d["t"] <= 25 else "miss") for d in rows))

for name, rows in (("neg-only", neg), ("pos-mode", pos), ("all", Q)):
    print(name, "n", len(rows), "MRR@25 %.4f" % mrr(rows), "rec@25 %.3f" % (sum(1 for d in rows if d["t"]) / len(rows)),
          hist(rows))

print("\nneg-only per list (sanpier order):")
for d in neg:
    p = byp[d["qk"]]
    print(" ", d["qk"], "t", d["t"], "t_nnpop", p["t"], "npool", d["n_pool"], "nlist", len(d["S"]),
          "votes2", d.get("votes"), "fused", round(d.get("fused_margin", 0), 3), "half", d["h"])
