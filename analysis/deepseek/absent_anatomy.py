"""Anatomy of the truths that are NOT in the candidate list.

Instruments
  * v66 SIM (694 molecules, real 0.51x pipeline, leak-free): only 4 truths are absent.
  * hardbench baseline_ranks (2,932 leak-free molecules, pool window +/-10 ppm capped at 60):
    2,842 truths inside the cap, 90 beyond it.  Per-engine ranks over the capped list.
"""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = R / "analysis/deepseek/work/absent"
OUT.mkdir(parents=True, exist_ok=True)

b = pd.read_parquet(R / "work/hardbench/baseline_ranks.parquet")
print("hardbench", b.shape, "| in cap", int(b.truth_in_cap.sum()), "| cut", int((~b.truth_in_cap).sum()))

engines = ["nn", "nn_pop", "eng", "rr8", "pop", "frag_def", "rr8_fused", "nn_ctrl", "nn_ens", "ens_pop", "rr8_fused_ens"]

print("\n=== A. truths CUT at the 60-candidate window cap (n=%d) ===" % int((~b.truth_in_cap).sum()))
cut = b[~b.truth_in_cap]
print("stratum:", cut.stratum.value_counts().to_dict())
print("truth_win_rank quantiles:", {q: int(cut.truth_win_rank.quantile(q)) for q in (0.1, .25, .5, .75, .9, 1.0)})
print("n_window quantiles:", {q: int(cut.n_window.quantile(q)) for q in (0.1, .25, .5, .75, .9, 1.0)})
print("truth_win_rank histogram (bins of 20):")
edges = [60, 80, 100, 150, 200, 300, 500]
print(pd.cut(cut.truth_win_rank, edges, right=True).value_counts().sort_index().to_string())
print("engine ranks on the cut set (61 = not in the capped list):")
for e in engines:
    v = cut[e].astype(float)
    print(f"  {e:14s} <=25 {(v<=25).mean():.3f}  <=40 {(v<=40).mean():.3f}  ==61 {(v>=61).mean():.3f}  median {v.median():.0f}")

print("\n=== B. in-cap truths (n=%d): how deep do they sit? ===" % int(b.truth_in_cap.sum()))
cap = b[b.truth_in_cap]
for e in engines:
    v = cap[e].astype(float)
    mrr = float(np.mean(np.where(v <= 25, 1 / v, 0)))
    print(f"  {e:14s} top1 {(v==1).mean():.3f} top5 {(v<=5).mean():.3f} top25 {(v<=25).mean():.3f} "
          f"tail26-60 {((v>25)&(v<=60)).mean():.3f} MRR25 {mrr:.3f}")

print("\n=== C. transfer: if the cap admitted more, would the engine rank it top 25? ===")
# conditional on the truth's window rank band, how often does the best engine put it <= 25
cap = cap.copy()
for lo, hi in ((1, 5), (6, 20), (21, 40), (41, 60)):
    d = cap[(cap.truth_win_rank >= lo) & (cap.truth_win_rank <= hi)]
    if len(d) == 0:
        continue
    print(f"  window rank {lo:>2}-{hi:>2}  n {len(d):4d}  " +
          "  ".join(f"{e} {float((d[e].astype(float)<=25).mean()):.2f}" for e in ("nn_ens", "rr8_fused_ens", "eng", "frag_def")))

print("\n=== D. SIM: stage ranks of the 690 truth rows ===")
Rr = pd.read_parquet(R / "analysis/deepseek/work/budget/sim_rank_rows.parquet")
S = pd.read_parquet(R / "analysis/deepseek/work/budget/sim_ranks.parquet")
tt = Rr[Rr.is_truth == 1].copy()
print("truth rows", len(tt))
for c in ("v_rank", "e_rank", "pc_rank", "fused_rank", "final_rank"):
    v = tt[c].astype(float)
    print(f"  {c:10s} <=1 {(v<=1).mean():.3f} <=5 {(v<=5).mean():.3f} <=25 {(v<=25).mean():.3f} "
          f"==99 {(v>=99).mean():.3f}  median {v.median():.0f}")
print("\nhow many channels hold the truth (rank<99):",
      (tt[["v_rank", "e_rank", "pc_rank"]] < 99).sum(axis=1).value_counts().sort_index().to_dict())
print("\nbest-channel rank of the truth:",
      tt[["v_rank", "e_rank", "pc_rank"]].min(axis=1).describe().round(1).to_dict())

late = tt[tt.final_rank.between(6, 40)]
print(f"\ntruths at final rank 6-40 (n={len(late)}):")
print(late[["mid", "fused_rank", "final_rank", "v_rank", "e_rank", "pc_rank", "fused_score", "gl", "ice"]]
      .sort_values("final_rank").to_string(index=False))

# fused-score margin to the 25th candidate's score
rows = []
for (mid, shard), g in Rr.groupby(["mid", "shard"]):
    tr = g[g.is_truth == 1]
    if len(tr) == 0:
        continue
    cut25 = g[g.final_rank == 25]
    rows.append(dict(mid=mid, shard=shard, truth_rank=int(tr.final_rank.iloc[0]),
                     truth_score=float(tr.fused_score.iloc[0]),
                     s25=float(cut25.fused_score.iloc[0]) if len(cut25) else np.nan,
                     n40=int(len(g))))
G = pd.DataFrame(rows)
G["gap"] = G.s25 - G.truth_score
print("\nscore margin truth vs the rank-25 candidate (positive = truth is below the cut line):")
print(G.groupby(G.truth_rank.gt(25)).gap.describe().round(4).to_string())
print("\ntruths below the cut line (rank>25) with their margin:",
      G[G.truth_rank > 25][["mid", "truth_rank", "truth_score", "s25", "gap"]].to_string(index=False))

# ===== absent 4: mechanism =====
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
T = pd.read_parquet(R / "analysis/deepseek/work/budget/sim_truth.parquet")
ab = S.loc[S["rank"] <= 0, ["mid", "shard"]]
A = T.merge(ab, on=["mid", "shard"])
print("\n=== E. the 4 absent SIM truths ===")
for r in A.itertuples():
    m = Chem.MolFromSmiles(str(r.smiles))
    f = CalcMolFormula(m) if m else "?"
    mw = ExactMolWt(m) if m else float("nan")
    cand = Rr[(Rr.mid == r.mid) & (Rr.shard == r.shard)]
    forms = sorted(cand.formula.unique()) if len(cand) else []
    print(f"  {r.mid} src={r.src} ik={r.ik} key={r.key} formula={f} M={mw:.2f} "
          f"cands={len(cand)} cand_formulas={forms[:4]} truth_formula_in_cands={f in forms} key_in_cands={r.key in set(cand.key)}")
