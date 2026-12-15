"""Prefilter test on r8_full: rank all by one cheap arm, keep top K, fuse z(cp)+z(v11) inside the K. Truth top25/top1."""
import numpy as np, pandas as pd
W = "C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
d = pd.read_pickle(W + "r8_full.pkl")
def z(v):
    v = np.asarray(v, float); ok = np.isfinite(v); o = np.zeros_like(v)
    if ok.sum() > 1 and v[ok].std() > 1e-12: o[ok] = (v[ok] - v[ok].mean()) / v[ok].std()
    return o
def rank_of(s, t):
    s = np.where(np.isfinite(s), s, -np.inf); return 1 + (s > s[t]).sum() + ((s == s[t]).sum() - 1) / 2.0
rows = [r for r in d["rows"] if r["qk"] in list(r["keys"])]
print("present", len(rows))
rng = np.random.default_rng(0)
for arm in ["v11", "cp", "random"]:
    for K in [100, 200, 300, 500]:
        res = []
        for r in rows:
            keys = list(r["keys"]); t = keys.index(r["qk"]); n = len(keys)
            pre = rng.random(n) if arm == "random" else np.where(np.isfinite(np.asarray(r[arm], float)), np.asarray(r[arm], float), -np.inf)
            keep = np.argsort(-pre, kind="stable")[:K]
            if t not in keep: res.append(999); continue
            cp = np.asarray(r["cp"], float)[keep]; v = np.asarray(r["v11"], float)[keep]
            res.append(rank_of(z(cp) + z(v), list(keep).index(t)))
        rk = np.array(res)
        print(f"{arm:6s} K={K:4d} kept {(rk<999).mean():.3f} top1 {(rk<=1).mean():.3f} top5 {(rk<=5).mean():.3f} top25 {(rk<=25).mean():.3f}")
