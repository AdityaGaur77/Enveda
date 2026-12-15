"""T13_NEG step 1: define negative-mode-only lists on r5 clean, print their base ranks/MRR."""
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
byp = {d["qk"]: d for d in Qp}
byq = {d["qk"]: d for d in Q}

def mode(g):
    pol = set(g.pol.astype(str).str.strip().str.lower())
    return sorted(pol)

rows = []
for qk, g in spectra.items():
    pol = mode(g)
    neg_only = all(p[:1] in ("n", "-") for p in pol)
    rows.append((qk, neg_only, pol, sorted(set(g.adduct.astype(str)))))

neg = [qk for qk, no, pol, ad in rows if no]
print("lists", len(rows), "true neg-only", len(neg))
print("pol sets:", Counter(tuple(p) for _, _, p, _ in rows))
print("neg-only adducts:", Counter(tuple(a) for q, no, p, a in rows if no))

def mrr(ds):
    return sum((1.0 / d["t"] if 1 <= d["t"] <= 25 else 0.0) for d in ds) / max(len(ds), 1)

def hist(ds):
    return dict(Counter(("r1" if d["t"] == 1 else "r2" if d["t"] == 2 else "r3-5" if 3 <= d["t"] <= 5
                         else "r6-25" if 6 <= d["t"] <= 25 else "miss") for d in ds))

print("\nqk               t_san t_nnpop npool nlist votes2 fused  h")
for qk in neg:
    d, p = byq[qk], byp[qk]
    print(f"{qk}  {d['t']:5d} {p['t']:6d} {d['n_pool']:5d} {len(d['S']):5d} {d.get('votes'):5d} "
          f"{d.get('fused_margin', 0):7.3f} {d['h']}")

for name, ds in (("neg-only san", [byq[q] for q in neg]), ("neg-only nnpop", [byp[q] for q in neg]),
                 ("all san", Q), ("all nnpop", Qp)):
    print(name, "n", len(ds), "MRR %.4f" % mrr(ds), "rec", sum(1 for d in ds if d["t"]) , hist(ds))
