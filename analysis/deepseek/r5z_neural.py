"""Lens Z: where GL is blind, which neural scorer wins - and does metadata say so?
All tables split md5(mid) parity fit/test. Small n everywhere is shown, not hidden."""
import numpy as np, pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
P = pd.read_csv(f"{R}/analysis/deepseek/work/r5z_models.csv")
import hashlib
P["half"] = ["fit" if int(hashlib.md5(str(m).encode()).hexdigest(), 16) % 2 == 0 else "test" for m in P.mid]
NEU = ["nn_best", "nn_ctrl", "nn_synth", "sb_msgym_arom", "sb_msgym_kek", "sb_msnlib", "sb_sverse"]
blind = P[P.gl_ftA_rank.isna()].copy()
cov = P[P.gl_ftA_rank.notna()].copy()
print(f"GL-blind {len(blind)} (fit {sum(blind.half=='fit')}/test {sum(blind.half=='test')}); GL-covered {len(cov)}")

print("\n=== GL-blind: neural scorers ===")
for s in NEU:
    v = blind[s + "_mrr"].dropna()
    vf = blind.loc[blind.half == "fit", s + "_mrr"].dropna()
    vt = blind.loc[blind.half == "test", s + "_mrr"].dropna()
    print(f"  {s:14s} cov {len(v):4d}  MRR {v.mean():.4f}  fit {vf.mean():.4f}  test {vt.mean():.4f}  top1 {np.mean(blind[s+'_rank']==1):.3f}")

best = blind[[s + "_rank" for s in NEU]].min(axis=1)
print(f"oracle best-of-7 truth@1 on GL-blind: {int((best==1).sum())}/{len(blind)} = {np.mean(best==1):.3f}")

print("\n=== metadata counts on GL-blind ===")
for k in ["pol", "n_spec", "ce_stepped", "adducts"]:
    print(" ", k, blind[k].value_counts().head(10).to_dict())

print("\n=== per-bucket neural MRR, GL-blind (bucket n>=40) ===")
blind["massq"] = pd.qcut(blind.mass, 4, labels=["Q1", "Q2", "Q3", "Q4"])
blind["libb"] = pd.cut(blind.libmax, [0, .825, .9, 2], labels=["<.825", ".825-.9", ">=.9"], include_lowest=True)
for col in ["pol", "n_spec", "ce_stepped", "massq", "libb"]:
    print(f"\n-- {col} --")
    print("  " + f"{'bucket':10s}{'n':>5s}{'f/t':>7s}" + "".join(f"{s[:9]:>10s}" for s in NEU))
    for val, g in blind.groupby(col, observed=True):
        if len(g) < 40:
            continue
        cells = []
        for s in NEU:
            v = g[s + "_mrr"].dropna()
            cells.append(f"{v.mean():10.3f}" if len(v) >= 20 else f"{'--':>10s}")
        print("  " + f"{str(val):10s}{len(g):5d}{sum(g.half=='fit'):3d}/{sum(g.half=='test'):3d}" + "".join(cells))

print("\n=== GL-blind: which scorer right@1 alone (pairwise vs nn_ctrl) ===")
for s in NEU:
    if s == "nn_ctrl":
        continue
    ok = blind[s + "_rank"].notna() & blind["nn_ctrl_rank"].notna()
    ra, rb = blind.loc[ok, s + "_rank"], blind.loc[ok, "nn_ctrl_rank"]
    print(f"  {s:14s} n={ok.sum():4d} both1 {np.mean((ra==1)&(rb==1)):.3f} A1only {np.mean((ra==1)&(rb!=1)):.3f} ctrl1only {np.mean((ra!=1)&(rb==1)):.3f}")
