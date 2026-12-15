"""TASK_ABSENT — stage anatomy of the truths the 0.51x pipeline loses.

Population: the leak-free v66 SIM (694 molecules, 6 shards) + hardbench baseline ranks.
Answers: (1) where the truth is, (2) which stage/cap drops it, (3) margin to the cut line,
(4) whether the truth's formula was ever in the generated window.
"""
import pathlib

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt

RDLogger.DisableLog("rdApp.*")

R = pathlib.Path(r"C:\Users\adity\Downloads\Enveda")
OUT = R / "analysis/deepseek/work/absent"
OUT.mkdir(parents=True, exist_ok=True)

S = pd.read_parquet(R / "analysis/deepseek/work/budget/sim_ranks.parquet")
T = pd.read_parquet(R / "analysis/deepseek/work/budget/sim_truth.parquet")
Rr = pd.read_parquet(R / "analysis/deepseek/work/budget/sim_rank_rows.parquet")
N = len(S)

print(f"molecules {N} | candidate rows {len(Rr)} | rows/mol {len(Rr)/Rr.groupby(['mid','shard']).ngroups:.1f}")

# ---- truth formula / mass ----------------------------------------------------------------------
def mol(smi):
    return Chem.MolFromSmiles(str(smi))

T = T.copy()
T["mol"] = [mol(s) for s in T.smiles]
T["tformula"] = [Chem.rdMolDescriptors.CalcMolFormula(m) if m is not None else None for m in T["mol"]]
T["tmass"] = [ExactMolWt(m) if m is not None else np.nan for m in T["mol"]]

# candidate formula set per molecule
cand_f = Rr.groupby(["mid", "shard"]).formula.agg(lambda v: set(v.dropna()))
T = T.merge(cand_f.rename("cand_formulas").reset_index(), on=["mid", "shard"], how="left")
T["cand_formulas"] = T.cand_formulas.apply(lambda x: x if isinstance(x, set) else set())
T["formula_in_list"] = [f in c for f, c in zip(T.tformula, T.cand_formulas)]
T["n_rows"] = T.mid.map(Rr.groupby("mid").size()).fillna(0).astype(int)

S2 = S.merge(T[["mid", "shard", "tformula", "tmass", "formula_in_list", "n_rows", "smiles", "ik", "key"]],
             on=["mid", "shard"], how="left")
print("\ntruth formula present in the generated candidate formulas:", S2.formula_in_list.value_counts().to_dict())
print("molecules with zero candidate rows:", int((S2.n_rows == 0).sum()))

# ---- cap sensitivity ---------------------------------------------------------------------------
tt = Rr[Rr.is_truth == 1].copy()
fr = tt.set_index(["mid", "shard"]).fused_rank
fin = tt.set_index(["mid", "shard"]).final_rank
print("\nCAP CURVE (uniform cap k on the pre-rerank fused list, then the same rerank):")
print(f"{'k':>4} {'fused<=k':>9} {'final<=k':>9} {'final<=25':>10}")
for k in (5, 10, 15, 20, 25, 30, 35, 40):
    f_in = (fr <= k).sum()
    fin_in = (fin <= k).sum()
    print(f"{k:4d} {f_in:9d} {fin_in:9d} {int((fin <= 25).sum()):10d}")

print("\nfinal_rank of truths at fused_rank>25:", tt.loc[tt.fused_rank > 25, ["mid", "fused_rank", "final_rank"]].
      to_string(index=False))

# ---- which channel carries the truth ------------------------------------------------------------
chan = tt.copy()
for c in ("v_rank", "e_rank", "pc_rank"):
    chan[c] = pd.to_numeric(chan[c], errors="coerce")
chan["best"] = chan[["v_rank", "e_rank", "pc_rank"]].min(axis=1)
chan["which"] = chan[["v_rank", "e_rank", "pc_rank"]].idxmin(axis=1)
chan.loc[chan.best > 40, "which"] = "none"
print("\nchannel that ranks the truth highest (min of v/e/pc; 99 = not in that channel):")
print(chan.which.value_counts().to_string())
print("\nbest channel rank quantiles:", chan.best.quantile([.5, .75, .9, .95, .99]).to_dict())
print("truths with no channel rank in the 40-list:", int((chan.best > 40).sum()))

# ---- margin to the cut line for the near-cut buckets --------------------------------------------
g = Rr.groupby(["mid", "shard"])
cut25 = g.fused_score.nth(24) if len(Rr) else None
cut = Rr[Rr.fused_rank == 25][["mid", "shard", "fused_score"]].rename(columns={"fused_score": "s25"})
tt2 = tt.merge(cut, on=["mid", "shard"], how="left")
tt2["margin"] = (tt2.s25 - tt2.fused_score) / tt2.s25
S3 = S.merge(tt2[["mid", "shard", "fused_rank", "final_rank", "fused_score", "s25", "margin"]],
             on=["mid", "shard"], how="left")
S3["bucket"] = np.where(S3["rank"] <= 0, "a_absent", np.where(S3["rank"] == 1, "rank1",
                     np.where(S3["rank"] <= 5, "b_2_5", np.where(S3["rank"] <= 25, "c_6_25", "d_gt25"))))
print("\nmargin of the truth to the rank-25 fused score (positive = truth below the cut line):")
for b in ("b_2_5", "c_6_25"):
    d = S3[(S3.bucket == b)].dropna(subset=["margin"])
    print(f"  {b}: n {len(d)}  margin median {d.margin.median():.3f}  "
          f"p10 {d.margin.quantile(.1):.3f}  p90 {d.margin.quantile(.9):.3f}  "
          f"share |margin|<0.10: {(d.margin.abs() < 0.10).mean():.3f}")

# ---- the absent four ----------------------------------------------------------------------------
ab = S3[S3.bucket == "a_absent"].copy()
pm = pd.read_parquet(R / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet")
pm["key"] = pm.key.astype(str)
pm["smiles"] = pm.smiles.astype(str)
pm_sm = pm.groupby("smiles").size()
print("\n=== the absent truths ===")
pmkey = set(pm["key"])
for _, r in ab.iterrows():
    forms = Rr[(Rr.mid == r["mid"]) & (Rr.shard == r["shard"])].formula.value_counts().to_dict()
    in_key = str(r["key"]) in pmkey
    in_smi = str(r["smiles"]) in pm_sm.index
    print(f"\n{r['mid']} shard {r['shard']} src {r['src']} | truth formula {r['tformula']} mass {r['tmass']:.4f}")
    print(f"  candidate rows {r['n_rows']} | formula in list {r['formula_in_list']} | candidate formulas {list(forms)[:6]}")
    print(f"  truth in pool by canonical key {in_key} | by verbatim SMILES {in_smi}")

# window size for the truth's own formula (+-10 ppm)
pmf = pm[pm.formula.notna() & pm["mass"].notna()]
idx = {f: np.sort(g["mass"].values.astype(float)) for f, g in pmf.groupby("formula", sort=False)}
print("\nwindow size for the absent truths' own formula (+-10 ppm in the 710k pool):")
for r in ab.itertuples():
    a = idx.get(r.tformula)
    if a is None:
        print(f"  {r.mid}: formula {r.tformula} not in pool at all")
        continue
    tol = r.tmass * 10e-6
    lo, hi = np.searchsorted(a, r.tmass - tol, "left"), np.searchsorted(a, r.tmass + tol, "right")
    print(f"  {r.mid}: formula {r.tformula} window {int(hi-lo)} of {len(a)} structures")

S3.to_parquet(OUT / "sim_stage_anatomy.parquet", index=False)
ab.to_parquet(OUT / "absent_four.parquet", index=False)
print("\nwrote", OUT / "sim_stage_anatomy.parquet", OUT / "absent_four.parquet")
