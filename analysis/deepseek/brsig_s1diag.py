import sys
sys.path.insert(0, r"C:/Users/adity/Downloads/Enveda/analysis/deepseek")
import pickle
import numpy as np
import brsig_price2 as P2

W = P2.W
B = P2.Bench()
FI = pickle.load(open(W + "brsig_feats_ice.pkl", "rb"))
FG = pickle.load(open(W + "brsig_feats_gl.pkl", "rb"))

for mode in ("six", "sangl"):
    C = P2.build_context(B, FI, FG, mode=mode)
    fires = []
    for c in C:
        if not c["covered"] or c["chal6"] is None or c["n25"] < 2:
            continue
        def m(t):
            z = P2.z25(np.array([x if x is not None else np.nan for x in (c["fi"] if t == "ice" else c["fg"])]))
            zc, zl = z[c["chal6"]], z[c["lead6"]]
            return (zc - zl) if (np.isfinite(zc) and np.isfinite(zl)) else None
        mi, mg = m("ice") if c["has_ice"] else None, m("gl") if c["has_gl"] else None
        ok = all((x is not None and x > 0) for x in (mi, mg) if x is not None)
        if ok:
            fires.append((c["qk"], c["set"], c["trank6"], mi, mg, c["votes"]))
    print(f"== {mode}: S1_only fires {len(fires)}")
    for f in fires:
        print("   %-14s %s trank6 %s  ice %+.3f gl %+.3f votes %s" % (
            f[0], f[1], f[2], -9 if f[3] is None else f[3], -9 if f[4] is None else f[4], f[5]))
