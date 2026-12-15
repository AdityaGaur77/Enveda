"""TASK_ABSENT final numbers: the 4 absent truths, deep-tier histograms, rescue ceilings."""
import json
import pathlib

import numpy as np
import pandas as pd

R = pathlib.Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"
OUT = W / "absent"
RNG = np.random.default_rng(11)


def boot(x, n=8000, stat=np.mean):
    x = np.asarray(x, float)
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    bs = stat(x[idx], axis=1)
    return float(stat(x)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


# ---------- 1. the 4 absent SIM truths ------------------------------------------------------
S = pd.read_parquet(W / "budget/sim_ranks.parquet")
Rr = pd.read_parquet(W / "budget/sim_rank_rows.parquet")
T = pd.read_parquet(W / "budget/sim_truth.parquet")
pm = pd.read_parquet(R / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet")
pm["key"] = pm.key.astype(str)
pm["formula"] = pm.formula.astype(str)

ab = S[S["rank"] <= 0]
print("rank==0 molecules:", len(ab))

from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")

recs = []
for m, sh in zip(ab.mid, ab.shard):
    t = T[(T.mid == m) & (T.shard == sh)].iloc[0]
    rows = Rr[(Rr.mid == m) & (Rr.shard == sh)]
    mol = Chem.MolFromSmiles(str(t.smiles))
    f = CalcMolFormula(mol) if mol else None
    mw = ExactMolWt(mol) if mol else np.nan
    forms = set(rows.formula.dropna())
    keys = set(rows.key.dropna())
    pool_n = pm[(pm.formula == f)]
    if len(rows) == 0:
        mech = "not_generated"
    elif f not in forms:
        mech = "wrong_formula"
    else:
        mech = "right_formula_wrong_structure"
    recs.append(dict(mid=m, shard=int(sh), src=t.src, key=t.key, formula=f, mass=round(float(mw), 3),
                     n_rows=len(rows), truth_formula_in_rows=bool(f in forms),
                     truth_key_in_rows=bool(t.key in keys), mechanism=mech,
                     pool_rows_same_formula=int(len(pool_n)),
                     pool_rows_same_formula_10ppm=int(
                         ((pool_n["mass"] - mw).abs() <= mw * 10e-6).sum()) if len(pool_n) else 0))
A = pd.DataFrame(recs)
print(A.to_string(index=False))
print("\nmechanism:", A.mechanism.value_counts().to_dict())
A.to_parquet(OUT / "absent_four_final.parquet", index=False)

# ---------- 2. deep tier histograms ---------------------------------------------------------
bd = json.loads((W / "big_depth_bench.json").read_text())["rows"]
D = pd.DataFrame(bd).merge(pd.read_parquet(W / "big_depth_windows.parquet")[["key", "n_rows", "n_keys"]],
                           on="key", how="left")
print("\ndeep tier n", len(D), "window rows p10/p50/p90:",
      [int(np.percentile(D.n_rows, q)) for q in (10, 50, 90)])

bins = [0, 25, 60, 200, 500, 1000, 3000, 10000, 10 ** 9]
labels = ["<=25", "26-60", "61-200", "201-500", "501-1k", "1-3k", "3-10k", ">10k"]
print(f"\n{'bin':>8} " + "".join(f"{c:>12}" for c in ("rank_pop", "rank_model", "rank_blend")))
for i, lab in enumerate(labels):
    lo, hi = bins[i], bins[i + 1]
    cnt = [int(((D[c] > lo) & (D[c] <= hi)).sum()) for c in ("rank_pop", "rank_model", "rank_blend")]
    print(f"{lab:>8} " + "".join(f"{c:12d}" for c in cnt))

print("\nwindow-size histogram of the deep-tier windows (n_rows):")
wbin = [0, 5000, 8000, 12000, 16000, 20000, 25000, 10 ** 9]
wlab = ["<5k", "5-8k", "8-12k", "12-16k", "16-20k", "20-25k", ">25k"]
h = pd.cut(D.n_rows, wbin, labels=wlab, right=True).value_counts().reindex(wlab)
print("  " + "  ".join(f"{k}:{int(v)}" for k, v in h.items()))

print("\nrank vs window size (Spearman):",
      round(float(D[["rank_blend", "n_rows"]].corr(method="spearman").iloc[0, 1]), 3))

mrr = np.where(D.rank_model <= 25, 1 / D.rank_model, 0.0)
mrrb = np.where(D.rank_blend <= 25, 1 / D.rank_blend, 0.0)
mrrp = np.where(D.rank_pop <= 25, 1 / D.rank_pop, 0.0)
for name, v in (("pop", mrrp), ("model", mrr), ("blend", mrrb)):
    m, lo, hi = boot(v)
    print(f"  MRR@25 {name:6s} {m:.4f} [{lo:.4f},{hi:.4f}]")

# ---------- 3. ceilings ---------------------------------------------------------------
print("\n--- ceiling arithmetic (budget.md: absent share 0.388, 1 MRR point = 1 board point) ---")
for share in (0.388, 0.442):
    for name, v in (("tier MRR@25 model", float(mrr.mean())),
                    ("tier MRR@60 model (big_depth headline)", 0.0324),
                    ("tier MRR@25 blend", float(mrrb.mean()))):
        print(f"  share {share:.3f} x {name:38s} = +{share * v:.4f}")
print("  -> best case (all 25 slots given to the tier, held-out scorer) = +0.012..+0.013")
print("  -> the frozen merge inserts 5 tier candidates -> +0.0048 measured (big_depth)")

# ---------- 4. hardbench: window size of the cut truths -----------------------------------
b = pd.read_parquet(R / "work/hardbench/baseline_ranks.parquet")
cut = b[~b.truth_in_cap]
print("\n--- hardbench cut truths (n=%d of %d) ---" % (len(cut), len(b)))
print("window size: p25 %d p50 %d p75 %d p90 %d max %d" % tuple(
    int(cut.n_window.quantile(q)) for q in (0.25, 0.5, 0.75, 0.9, 1.0)))
print("window size, in-cap truths: p50 %d p90 %d" % (
    int(b[b.truth_in_cap].n_window.median()), int(b[b.truth_in_cap].n_window.quantile(.9))))
print("overshoot beyond the 60 cap: p25 %d p50 %d p75 %d max %d" % tuple(
    int((cut.truth_win_rank - 60).quantile(q)) for q in (0.25, 0.5, 0.75, 1.0)))

# upper bound of a frag_def-built cap: frag_def prefers the truth to the eng-chosen rivals
for lo, hi in ((61, 100), (101, 200), (201, 500)):
    d = b[(b.truth_win_rank >= lo) & (b.truth_win_rank <= hi)]
    if len(d) < 5:
        continue
    m, l, h = boot((d.frag_def.astype(float) <= 25).values.astype(float))
    print(f"  band {lo}-{hi} n {len(d):3d}: frag_def top25 {m:.3f} [{l:.3f},{h:.3f}]  "
          f"(truth vs the 60 eng-chosen rivals)")

print("\nabsent-bucket overlap arithmetic: cap-dropped truths are %.4f of all truths, "
      "the absent bucket is 0.388-0.442" % float((~b.truth_in_cap).mean()))
print("  -> a perfect cap fix recovers at most %.1f%% of the absent bucket on this bench"
      % (100 * float((~b.truth_in_cap).mean()) / 0.388))
print("  -> at rank<=3 (1/3 mass): board = %.4f" % (float((~b.truth_in_cap).mean()) * (1 / 3)))
