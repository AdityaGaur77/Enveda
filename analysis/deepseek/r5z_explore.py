"""Lens Z exploration: per-scorer MRR by metadata slice (bench_npc)."""
import numpy as np
import pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
P = pd.read_csv(f"{R}/analysis/deepseek/work/r5z_models.csv")
S = ["gl_ftA", "gl_stock", "nn_best", "nn_ctrl", "nn_synth", "sb_msgym_arom", "sb_msgym_kek", "sb_msnlib", "sb_sverse"]

def add_class(df):
    df = df.copy()
    a = df.adducts.fillna("")
    df["adduct_class"] = np.select(
        [a.str.count(";") > 0, a.str.startswith("[M+H]+"), a.str.startswith("[M-H]-"), a.str.startswith("[M+NH4]+")],
        ["multi", "MH+", "MH-", "MNH4+"], default="other")
    df["mass_q"] = pd.qcut(df.mass, 4, labels=["Q1", "Q2", "Q3", "Q4"])
    df["lib_b"] = pd.cut(df.libmax, [0, .825, .90, 2.0], labels=["<.825", ".825-.90", ">=.90"], include_lowest=True)
    return df

P = add_class(P)
print("n =", len(P))

def table(key, minn=30):
    print(f"\n===== by {key} =====")
    hdr = f"{'slice':12s} {'n':>5s} " + " ".join(f"{s[:11]:>11s}" for s in S)
    print(hdr)
    for val, g in P.groupby(key, observed=True):
        if len(g) < minn:
            continue
        cells = []
        for s in S:
            v = g[s + "_mrr"].dropna()
            cells.append(f"{v.mean():11.3f}" if len(v) else f"{'na':>11s}")
        print(f"{str(val):12s} {len(g):5d} " + " ".join(cells))

for k in ["pol", "n_spec", "adduct_class", "ce_stepped", "mass_q", "lib_b"]:
    table(k)

print("\n===== oracle overlap (which scorer is truth@1) =====")
for s in S:
    print(f"  {s:15s} truth@1 {int((P[s + '_rank'] == 1).sum()):4d}  ever-best ", end="")
    best = P[[x + "_rank" for x in S]].min(axis=1)
    print(f"{int(((P[s + '_rank'] == best) & (best == 1)).sum()):4d}")
any1 = (P[[s + "_rank" for s in S]].min(axis=1) == 1)
print(f"any scorer truth@1: {int(any1.sum())}/{len(P)} = {any1.mean():.3f}")

# correlation between scorers' truth ranks
print("\nrank corr (spearman of truth rank, pairwise complete):")
rk = P[[s + "_rank" for s in S]].replace([np.inf], np.nan)
print(rk.corr(method="spearman").round(2).to_string())
