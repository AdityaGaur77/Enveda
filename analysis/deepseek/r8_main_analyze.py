"""Main-session analysis of r8 pickles: truth rank (tie-averaged) per arm. Usage: python r8_main_analyze.py <pkl> [leakwall]"""
import sys
import numpy as np
import pandas as pd
W = "C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
d = pd.read_pickle(W + sys.argv[1])
def z(v):
    v = np.asarray(v, float); ok = np.isfinite(v); o = np.zeros_like(v)
    if ok.sum() > 1 and v[ok].std() > 1e-12: o[ok] = (v[ok] - v[ok].mean()) / v[ok].std()
    return o
def trank(s, t):
    s = np.where(np.isfinite(np.asarray(s, float)), np.asarray(s, float), -np.inf)
    return 1 + (s > s[t]).sum() + ((s == s[t]).sum() - 1) / 2.0
rng = np.random.default_rng(0); rec = []
for r in d["rows"]:
    keys = list(r["keys"])
    if r["qk"] not in keys:
        rec.append(dict(qk=r["qk"], n=len(keys), present=False)); continue
    t = keys.index(r["qk"])
    arms = dict(cp=r["cp"], v11=r["v11"], san=r["san"], fused=z(r["cp"]) + z(r["v11"]), random=rng.random(len(keys)))
    rec.append(dict(qk=r["qk"], n=len(keys), present=True, **{a: trank(s, t) for a, s in arms.items()}))
df = pd.DataFrame(rec)
p = df[df.present]
print(sys.argv[1], "queries", len(df), "truth present", len(p), "pool median", int(df.n.median()))
for a in ["cp", "v11", "fused", "san", "random"]:
    rk = p[a].to_numpy(float)
    b = [(rk[rng.integers(0, len(rk), len(rk))] <= 25).mean() for _ in range(2000)]
    print(f"{a:6s} top1 {(rk<=1).mean():.3f} top5 {(rk<=5).mean():.3f} top25 {(rk<=25).mean():.3f} "
          f"[{np.percentile(b,2.5):.3f},{np.percentile(b,97.5):.3f}] median {np.median(rk):.1f} mrr25 {np.where(rk<=25,1/rk,0).mean():.3f}")
pb = p.assign(b=pd.cut(p.n, [0, 50, 200, 700, 2001]))
for b, g in pb.groupby("b", observed=True):
    rk = g.fused
    print(f"pool {str(b):12s} n={len(g):3d} fused top1 {(rk<=1).mean():.2f} top25 {(rk<=25).mean():.2f} median {rk.median():.1f} | random median {g.random.median():.0f}")
df.to_csv(W + sys.argv[1].replace(".pkl", "_ranks.csv"), index=False)
