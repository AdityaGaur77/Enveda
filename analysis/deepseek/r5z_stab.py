"""Lens Z: is the metadata interaction (ctrl vs sverse) stable across md5 halves?"""
import hashlib
import numpy as np, pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
P = pd.read_csv(f"{R}/analysis/deepseek/work/r5z_models.csv")
P["half"] = ["fit" if int(hashlib.md5(str(m).encode()).hexdigest(), 16) % 2 == 0 else "test" for m in P.mid]
blind = P[P.gl_ftA_rank.isna()].copy()
blind["massq"] = pd.qcut(blind.mass, 4, labels=["Q1", "Q2", "Q3", "Q4"])
blind["ad"] = blind.adducts.map(lambda a: "[M+H]+" if a == "[M+H]+" else "[M-H]-" if a == "[M-H]-"
                               else "[M+NH4]+" if a == "[M+NH4]+" else "mixed/other")
A, B = "nn_ctrl", "sb_sverse"

def cell(g):
    return (len(g), g[g.half == "fit"][A + "_mrr"].mean(), g[g.half == "fit"][B + "_mrr"].mean(),
            g[g.half == "test"][A + "_mrr"].mean(), g[g.half == "test"][B + "_mrr"].mean(),
            len(g[g.half == "fit"]), len(g[g.half == "test"]))

print(f"GL-blind {len(blind)}; cell = n, fit {A}, fit {B}, test {A}, test {B}, n_fit, n_test")
print(f"{'cell':16s}{'n':>5s}{'fA':>8s}{'fB':>8s}{'tA':>8s}{'tB':>8s}{'nf':>5s}{'nt':>5s}  A-B fit / test")
for col in ["massq", "ad", "pol", "n_spec"]:
    print(f"\n-- {col} --")
    for val, g in blind.groupby(col, observed=True):
        if len(g) < 40:
            continue
        n, fa, fb, ta, tb, nf, nt = cell(g)
        print(f"{str(val):16s}{n:5d}{fa:8.3f}{fb:8.3f}{ta:8.3f}{tb:8.3f}{nf:5d}{nt:5d}  {fa-fb:+.3f} / {ta-tb:+.3f}")

# pooled: does the sign of (ctrl - sverse) by mass quartile repeat?
print("\n-- massq x half raw --")
for val, g in blind.groupby("massq", observed=True):
    for h in ["fit", "test"]:
        s = g[g.half == h]
        print(f"  {val} {h}: n={len(s)} ctrl {s[A+'_mrr'].mean():.3f} sverse {s[B+'_mrr'].mean():.3f} diff {s[A+'_mrr'].mean()-s[B+'_mrr'].mean():+.3f}")
