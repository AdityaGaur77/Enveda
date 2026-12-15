"""Lens Z descriptive tables from work/r5z_models.csv (bench_npc)."""
import numpy as np, pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
P = pd.read_csv(f"{R}/analysis/deepseek/work/r5z_models.csv")

SC = ["gl_ftA", "gl_stock", "nn_best", "nn_ctrl", "nn_synth", "sb_msgym_arom", "sb_msgym_kek", "sb_msnlib", "sb_sverse"]

print("=== standalone MRR@25 per scorer ===")
for s in SC:
    v = P[s + "_mrr"].dropna()
    print(f"  {s:14s} n={len(v):4d}  MRR {v.mean():.4f}")

print("\n=== MRR by metadata bucket (only n>=60 cells) ===")
def table(col, groups):
    print(f"\n-- {col} --")
    hdr = "  " + f"{'bucket':18s}" + "".join(f"{s[:10]:>11s}" for s in SC)
    print(hdr)
    for name, sub in groups:
        if len(sub) < 60:
            continue
        cells = []
        for s in SC:
            v = sub[s + "_mrr"].dropna()
            cells.append(f"{v.mean():11.3f}" if len(v) >= 30 else f"{'--':>11s}")
        print("  " + f"{str(name):18s}" + "".join(cells))

table("pol", list(P.groupby("pol")))
table("n_spec", list(P.groupby("n_spec")))
table("ce_stepped", list(P.groupby("ce_stepped")))
table("ce_nuniq", [("0", P[P.ce_nuniq == 0]), ("1-2", P[P.ce_nuniq.between(1, 2)]), ("3+", P[P.ce_nuniq >= 3])])
P["massq"] = pd.qcut(P.mass, 4, labels=["Q1", "Q2", "Q3", "Q4"])
table("mass quartile", list(P.groupby("massq", observed=True)))
P["libb"] = pd.cut(P.libmax, [0, .825, .9, 2], labels=["<.825", ".825-.9", ">=.9"], include_lowest=True)
table("libmax band", list(P.groupby("libb", observed=True)))
P["admain"] = P.adducts.map(lambda a: "[M+H]+" if a == "[M+H]+" else "[M-H]-" if a == "[M-H]-" else
                          "[M+NH4]+" if a == "[M+NH4]+" else "mixed/other")
table("adduct", list(P.groupby("admain")))

print("\n=== pairwise on molecules both covered (A vs B, rank of truth) ===")
for i in range(len(SC)):
    for j in range(i + 1, len(SC)):
        a, b = SC[i], SC[j]
        ok = P[a + "_rank"].notna() & P[b + "_rank"].notna()
        if ok.sum() < 100:
            continue
        ra, rb = P.loc[ok, a + "_rank"].values, P.loc[ok, b + "_rank"].values
        both1 = np.mean((ra == 1) & (rb == 1))
        a1 = np.mean((ra == 1) & (rb != 1))
        b1 = np.mean((ra != 1) & (rb == 1))
        print(f"  {a:14s} vs {b:14s} n={ok.sum():4d}  both1 {both1:.3f}  A1only {a1:.3f}  B1only {b1:.3f}  neither {1-both1-a1-b1:.3f}")
