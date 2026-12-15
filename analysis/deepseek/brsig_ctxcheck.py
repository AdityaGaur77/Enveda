import sys
sys.path.insert(0, r"C:/Users/adity/Downloads/Enveda/analysis/deepseek")
import pickle
import numpy as np
import brsig_price2 as P2

W = P2.W
B = P2.Bench()
FG = pickle.load(open(W + "brsig_feats_gl.pkl", "rb"))

for mode in ("six", "sangl"):
    C = P2.build_context(B, {}, FG, mode=mode)
    for nm, key in (("fused4 window", "trank"), ("ctx baseline", "trank6")):
        tr = [c[key] for c in C if c["trank6"] is not None or key == "trank"]
        tr = [t for t in tr if t is not None]
        if not tr:
            continue
        rr = np.mean([1.0 / t if t <= 25 else 0.0 for t in tr])
        top1 = np.mean([t == 1 for t in tr])
        top2 = np.mean([t <= 2 for t in tr])
        print(f"{mode:6s} {nm:14s} n={len(tr):3d} top1 {top1:.3f} top2 {top2:.3f} MRR@25 {rr:.4f}")
# fused4 ranking over the whole prefix (not just window)
tr_all = [r["trank"] for r in B.rows if r["trank"] is not None]
print("fused4 full-prefix: n=%d top1 %.3f MRR@25 %.4f" % (
    len(tr_all), np.mean([t == 1 for t in tr_all]), np.mean([1.0 / t if t <= 25 else 0 for t in tr_all])))
