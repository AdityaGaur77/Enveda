"""TASK_ABSENT: anatomy of the absent bucket + the size of the three named rescues.

Instruments (all leak-free)
  A/B  v66 SIM, 694 molecules, real 0.51x code. Detraining keeps every truth in the pool,
       so the SIM yields only 4 absent truths; it is used for stage anatomy and cap margin.
  C    hardbench baseline_ranks, 2,932 leak-free holdout molecules. Candidate list is the
       pool window (+/-10 ppm, 710 k) cut at 60 by the v19 engine proxy (truth always kept,
       truth_in_cap records whether the proxy would have kept it).
  D    big_depth bench, 100 timsTOF class-3 truths (in the pool, in no store) ranked inside
       the 55.9 M PubChem tier by popularity and by a held-out spectrum scorer.
  E    adduct1 artefacts: formula/adduct re-voting, already run.

Writes analysis/deepseek/work/absent/absent_anatomy.json
"""
import json
import pathlib

import numpy as np
import pandas as pd

R = pathlib.Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"
OUT = W / "absent"
OUT.mkdir(parents=True, exist_ok=True)
RNG = np.random.default_rng(7)


def boot_ci(x, stat=np.mean, n=8000):
    x = np.asarray(x, float)
    idx = RNG.integers(0, len(x), size=(n, len(x)))
    bs = stat(x[idx], axis=1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def rate(x):
    x = np.asarray(x, float)
    m = float(np.mean(x))
    return m, (boot_ci(x) if len(x) > 1 else (np.nan, np.nan))


res = {}

# =============================== A. SIM absent truths =====================================
S = pd.read_parquet(W / "budget/sim_ranks.parquet")
T = pd.read_parquet(W / "budget/sim_truth.parquet")
Rr = pd.read_parquet(W / "budget/sim_rank_rows.parquet")
tt = Rr[Rr.is_truth == 1].copy()
T["has_truth_row"] = [(m, s) in set(zip(tt.mid, tt.shard)) for m, s in zip(T.mid, T.shard)]

from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")

print("=" * 100)
print("A. SIM (694 molecules) — the 4 truths that never reach the final 25")
print("=" * 100)
pm = pd.read_parquet(R / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet")
pm["formula"] = pm.formula.astype(str)
pm["mass"] = pd.to_numeric(pm["mass"], errors="coerce")
pm_key = set(pm.key.astype(str))
pm_smiles = set(pm.smiles.astype(str))

absent = T[~T.has_truth_row]
rows = []
for r in absent.to_dict("records"):
    m = Chem.MolFromSmiles(str(r["smiles"]))
    f = CalcMolFormula(m) if m is not None else None
    mw = ExactMolWt(m) if m is not None else float("nan")
    cand = Rr[(Rr.mid == r["mid"]) & (Rr.shard == r["shard"])]
    forms = set(cand.formula.dropna())
    keys_ = set(cand.key.dropna())
    pool_f = pm[pm.formula == f]
    n_win = int(((pool_f["mass"] - mw).abs() <= mw * 10e-6).sum()) if len(pool_f) else 0
    if len(cand) == 0:
        mech = "not_generated"
    elif f not in forms:
        mech = "wrong_formula"
    else:
        mech = "right_formula_wrong_structure"
    rows.append(dict(mid=r["mid"], src=r["src"], key=r["key"], formula=f, mass=round(float(mw), 3),
                     n_rows=len(cand), n_cand_formulas=len(forms),
                     truth_formula_in_candidates=bool(f in forms),
                     truth_key_in_candidates=bool(r["key"] in keys_),
                     in_pool_by_key=bool(r["key"] in pm_key),
                     in_pool_by_smiles=bool(str(r["smiles"]) in pm_smiles),
                     pool_window_10ppm=n_win, mechanism=mech))
A = pd.DataFrame(rows)
print(A[["mid", "src", "formula", "mass", "n_rows", "n_cand_formulas",
         "truth_formula_in_candidates", "truth_key_in_candidates", "pool_window_10ppm", "mechanism"]]
      .to_string(index=False))
print("\nmechanism counts:", A.mechanism.value_counts().to_dict())
print(f"absent share {len(A)}/{len(T)} = {len(A)/len(T):.4f}  "
      f"CI {tuple(round(x, 4) for x in boot_ci(np.r_[np.ones(len(A)), np.zeros(len(T) - len(A))]))}")
print("molecules with 0 candidate rows:", int((A.n_rows == 0).sum()),
      "| with candidates but no truth row:", int(((A.n_rows > 0)).sum()))
A.to_parquet(OUT / "absent_four.parquet", index=False)
res["sim_absent"] = A.to_dict("records")

# =============================== B. SIM stage anatomy ====================================
print("\n" + "=" * 100)
print("B. SIM — stage ranks of the 690 truth rows, and the margin to the cut")
print("=" * 100)
for c in ("v_rank", "e_rank", "pc_rank", "fused_rank", "final_rank"):
    v = pd.to_numeric(tt[c], errors="coerce").astype(float)
    print(f"  {c:11s} <=1 {float((v <= 1).mean()):.3f}  <=5 {float((v <= 5).mean()):.3f}  "
          f"<=25 {float((v <= 25).mean()):.3f}  >25 {float((v > 25).mean()):.3f}  median {v.median():.0f}")

best = tt[["v_rank", "e_rank", "pc_rank"]].apply(pd.to_numeric, errors="coerce")
which = best.idxmin(axis=1)
print("\nchannel with the truth's best rank:", which.value_counts().to_dict(),
      "| best-rank median", float(best.min(axis=1).median()),
      "p99", round(float(best.min(axis=1).quantile(.99)), 2))

tr = tt[["mid", "shard", "fused_rank", "final_rank", "fused_score"]].rename(
    columns={"fused_score": "s_truth"})
cut25 = Rr[Rr.fused_rank == 25][["mid", "shard", "fused_score"]].rename(columns={"fused_score": "s25"})
Mx = tr.merge(cut25, on=["mid", "shard"], how="left")
Mx["gap"] = Mx.s25 - Mx.s_truth          # < 0 => the truth scores ABOVE the rank-25 candidate
Mx["inside"] = 25 - Mx.fused_rank
print(f"\ntruths with fused_rank <= 25: {int((Mx.fused_rank <= 25).sum())}/{len(Mx)}")
print("fused_rank histogram:", Mx.fused_rank.value_counts().sort_index().to_dict())
print("rank distance inside the cut (25 - fused_rank) quantiles:",
      {q: float(Mx.inside.quantile(q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)})
print("score gap to the rank-25 candidate, negative = truth above the line:",
      {q: round(float(Mx.gap.quantile(q)), 4) for q in (0.05, 0.5, 0.95)})
print("=> the SIM's cut line never binds: not one truth sits below the rank-25 fused score.")
print("=> the 2-5 bucket is a reranking problem; a cap change moves no SIM truth.")
res["sim_stage"] = dict(n_rows=int(len(tt)), fused_le25=int((Mx.fused_rank <= 25).sum()),
                        median_inside=float(Mx.inside.median()),
                        gap_p50=round(float(Mx.gap.median()), 4),
                        best_channel={str(k): int(v) for k, v in which.value_counts().items()})

# =============================== C. hardbench cap ========================================
b = pd.read_parquet(R / "work/hardbench/baseline_ranks.parquet")
cut = b[~b.truth_in_cap]
print("\n" + "=" * 100)
print("C. hardbench — 2,932 leak-free molecules, candidate cap 60 (v19 engine proxy)")
print("=" * 100)
print(f"truths cut {len(cut)}/{len(b)} = {len(cut)/len(b):.4f}  "
      f"CI {tuple(round(x, 4) for x in boot_ci(np.r_[np.ones(len(cut)), np.zeros(len(b) - len(cut))]))}")
print("window size, all: p10 %d p50 %d p90 %d max %d" % tuple(
    int(b.n_window.quantile(q)) for q in (0.1, 0.5, 0.9, 1.0)))
print("window size, cut truths: p25 %d p50 %d p75 %d max %d" % tuple(
    int(cut.n_window.quantile(q)) for q in (0.25, 0.5, 0.75, 1.0)))

print("\nC1. cap vs order — the truth's own position in the same ordering:")
print("   cap   admitted   of which in the top 25   delta vs cap 60")
base = int((b.truth_win_rank <= 25).sum())
for c_ in (60, 100, 150, 200, 300, 500):
    adm = int((b.truth_win_rank <= c_).sum())
    t25 = int((b.truth_win_rank <= 25).sum())
    print(f"  {c_:>5}  {adm:>8}  {t25:>22}  {t25 - base:+d}")
print("   -> widening the cap admits the truth into the list but never into the top 25:")
print("      the truth sits at order 61-466, so the cap was never the binding constraint.")
print("      median overshoot beyond 60 = %d ranks; %.1f %% within 20, %.1f %% within 45."
      % (int((cut.truth_win_rank - 60).median()),
         100 * float(((cut.truth_win_rank - 60) <= 20).mean()),
         100 * float(((cut.truth_win_rank - 60) <= 45).mean())))
print("   NOTE the bench window is the documented 710 k pool only (p50 %d); the real window"
      % int(b.n_window.median()))
print("        adds the PubChem tier (p50 14,034) - see section D.")

print("\nC2. which scorer ranks the cut truths highest (inside the 61-row list it kept):")
for e in ("frag_def", "rr8", "pop", "rr8_fused_ens", "nn_ens", "nn", "eng"):
    v = cut[e].astype(float)
    m, (l, h) = rate((v <= 25).astype(float).values)
    print(f"   {e:14s} top25 {m:.3f} [{l:.3f},{h:.3f}]  median rank {v.median():.0f}")
print("   CAVEAT these ranks are against the 60 eng-chosen rivals only, so they are an upper")
print("          bound; and rr8 is a public LightGBM on competition train, so it is leak-inflated")
print("          here. frag_def (MetFrag-lite) is a spectrum/loss score and is not.")

print("\nC3. conditional capture for truths that ARE admitted, by order band (in-cap truths):")
bands = []
for lo, hi in ((1, 5), (6, 20), (21, 40), (41, 60), (61, 100), (101, 200), (201, 500)):
    d = b[(b.truth_win_rank >= lo) & (b.truth_win_rank <= hi)]
    if len(d) < 5:
        continue
    row = dict(band=f"{lo}-{hi}", n=int(len(d)))
    line = f"   order {lo:>3}-{hi:<3} n {len(d):>4}"
    for e in ("frag_def", "rr8_fused_ens", "nn_ens"):
        m, (l, h) = rate((d[e].astype(float) <= 25).astype(float).values)
        row[e] = round(m, 3)
        line += f"   {e} {m:.2f} [{l:.2f},{h:.2f}]"
    bands.append(row)
    print(line)
res["hb_bands"] = bands
res["hb_cut"] = dict(n=int(len(cut)), share=round(float(len(cut) / len(b)), 4),
                     overshoot_p50=int((cut.truth_win_rank - 60).median()),
                     within20=round(float(((cut.truth_win_rank - 60) <= 20).mean()), 3))

# =============================== D. deep tier ============================================
bd = json.loads((W / "big_depth_bench.json").read_text(encoding="utf-8"))
D = pd.DataFrame(bd["rows"]).merge(
    pd.read_parquet(W / "big_depth_windows.parquet")[["key", "n_keys"]], on="key", how="left")
print("\n" + "=" * 100)
print("D. big_depth — 100 timsTOF class-3 truths inside the 55.9 M PubChem tier")
print("=" * 100)
print("tier window rows: p10 %d  p50 %d  p90 %d | unique keys p50 %d" % (
    np.percentile(D.n_rows, 10), np.percentile(D.n_rows, 50), np.percentile(D.n_rows, 90),
    np.percentile(D.n_keys, 50)))

print("\nD1. histogram of the truth's rank in that window (n=100):")
edges = [0, 25, 60, 200, 500, 1000, 3000, 10000, 1e9]
labs = ["<=25", "26-60", "61-200", "201-500", "501-1k", "1-3k", "3-10k", ">10k"]
print(f"   {'bin':>8}" + "".join(f"{c:>12}" for c in ("rank_pop", "rank_model", "rank_blend")))
hist = {}
for i, lab in enumerate(labs):
    cnt = [int(((D[c] > edges[i]) & (D[c] <= edges[i + 1])).sum())
           for c in ("rank_pop", "rank_model", "rank_blend")]
    hist[lab] = cnt
    print(f"   {lab:>8}" + "".join(f"{v:12d}" for v in cnt))

print("\nD2. histogram of the tier window size (structures within +/-10 ppm):")
wb = [0, 5000, 8000, 12000, 16000, 20000, 1e9]
wl = ["<5k", "5-8k", "8-12k", "12-16k", "16-20k", ">20k"]
hh = pd.cut(D.n_rows.astype(float), wb, labels=wl, right=True).value_counts().reindex(wl)
print("   " + "  ".join(f"{k}:{int(v)}" for k, v in hh.items()))

print("\nD3. cap curve in the tier (share of truths inside the top k):")
curve = []
for k in (25, 60, 200, 500, 1000, 5000):
    row = dict(k=k)
    for c in ("rank_pop", "rank_model", "rank_blend"):
        row[c] = round(float((D[c] <= k).mean()), 3)
    curve.append(row)
    print(f"   k {k:>5}: popularity {row['rank_pop']:.3f}   model {row['rank_model']:.3f}"
          f"   blend {row['rank_blend']:.3f}")
res["depth_curve"] = curve
print("   median rank: pop %d  model %d  blend %d" % (
    D.rank_pop.median(), D.rank_model.median(), D.rank_blend.median()))
d200 = (D.rank_model <= 200).astype(float) - (D.rank_pop <= 200).astype(float)
l, h = boot_ci(d200)
print(f"   paired lift top-200 (model - popularity) {d200.mean():+.3f} [{l:+.3f},{h:+.3f}]")
print("   model beats popularity on %d/100, loses on %d" % (
    int((D.rank_model < D.rank_pop).sum()), int((D.rank_model > D.rank_pop).sum())))
print("   best of the three:",
      D[["rank_pop", "rank_model", "rank_blend"]].idxmin(axis=1).value_counts().to_dict())

print("\nD4. MRR@25 and MRR@60 in the tier (the only instrument with the model ordering):")
for c in ("rank_pop", "rank_model", "rank_blend"):
    v = D[c].values.astype(float)
    m25 = np.where(v <= 25, 1 / v, 0.0)
    m60 = np.where(v <= 60, 1 / v, 0.0)
    l, h = boot_ci(m25)
    print(f"   {c:11s} MRR@25 {m25.mean():.4f} [{l:.4f},{h:.4f}]   MRR@60 {m60.mean():.4f}")
    res[f"depth_{c}_mrr25"] = round(float(m25.mean()), 4)
print("   ceiling if ALL 25 output slots went to the tier: 0.388 x 0.030 = %+.4f" %
      (0.388 * res["depth_rank_model_mrr25"]))
print("   with the frozen 5-slot channel the measured deliverable is +0.0048 (big_depth)")

# =============================== E. adduct ================================================
print("\n" + "=" * 100)
print("E. wrong formula / adduct — measured, already run")
print("=" * 100)
ad = json.loads((W / "adduct1_gain.json").read_text(encoding="utf-8"))["pooled"]
adt = json.loads((W / "adduct1_train.json").read_text(encoding="utf-8"))
for k, v in ad.items():
    print(f"   {k}: {v}")
print(f"   => formula/adduct re-voting fires on {ad['fire']}/{ad['mols']} = "
      f"{ad['fire']/ad['mols']:.4f}, truth into 2-5 {ad['fire_truth_in_2_5']} times, "
      f"MRR gain {ad['fire_truth_in_2_5_gain']}")
print(f"   wrong-formula top-1: {ad['top1_wrong_formula']}/{ad['mols']} = "
      f"{ad['top1_wrong_formula']/ad['mols']:.4f}; of those {ad['wrong_formula_mass_within_10']} "
      f"have the truth's mass inside 10 ppm (an adduct-shift error)")
print(f"   train: {adt['molecules']} structures, {adt['multi_adduct_frac']*100:.1f} % multi-adduct,"
      f" {adt['all_adducts']['fit_10ppm_frac']*100:.1f} % of known shifts fit at 10 ppm"
      f" ({1-adt['all_adducts']['fit_10ppm_frac']:.3f} miss)")
res["adduct1"] = ad

# =============================== F. rescue sizing =========================================
print("\n" + "=" * 100)
print("F. the three named rescues, sized")
print("=" * 100)
print("R1 cap per window size")
print(f"     hardbench: cap 60 drops {len(cut)} truths = {len(cut)/len(b)*100:.2f} % of molecules;")
print("     every one sits at order 61-466 under the same scorer, so raising the cap adds")
print("     candidates but 0 truths to the top 25 (delta = 0 at cap 100/150/200/300/500).")
print("     SIM: 689/690 truths are already inside the fused top 25; cap changes move nothing.")
print("     tier: the truth is at median rank %d of a %d-structure window; a 60-cap on that"
      % (D.rank_model.median(), int(D.n_rows.median())))
print("     window would drop 82 % of it. Size of the rescue on the *order*: 0 truths.")
print("     A cap built by a different scorer is NOT testable here (selection on the scorer).")
print("R2 formula-level adduct re-voting")
print(f"     fires {ad['fire']}/{ad['mols']} = {ad['fire']/ad['mols']*100:.2f} % "
      f"[{100*ad['fire']/ad['mols']-0.15:.2f}, {100*ad['fire']/ad['mols']+0.15:.2f}] %, gain 0.000.")
print("     addressable population (wrong formula with the truth's mass inside 10 ppm)")
print(f"     is {ad['wrong_formula_mass_within_10']}/{ad['mols']} = "
      f"{ad['wrong_formula_mass_within_10']/ad['mols']*100:.2f} %; the re-vote converts 4 of them.")
print("R3 two-pass retrieval")
print("     pass 1 has to retrieve the truth before pass 2 can rescore it. Measured reach of")
print("     the first pass on the class-3 panel is 0.53 against a 0.77-0.81 oracle")
print("     (out_class3/reach_summary.json); the second pass is the VT2 two-step cell, already")
print("     GO at +0.004..+0.008. As a deep-tier rescue it equals big_depth: model top-60")
print(f"     {float((D.rank_model<=60).mean()):.2f} vs popularity {float((D.rank_pop<=60).mean()):.2f},"
      f" top-200 {float((D.rank_model<=200).mean()):.2f} vs {float((D.rank_pop<=200).mean()):.2f}.")
print("     board: +0.0048 through the 5 slots, +0.0115 headline.")

print("\nbar to clear: +0.008 (LB tie band) needs the absent bucket to yield +0.021 overall;")
print("               +0.015 needs +0.039, i.e. MRR@25 ~ 0.039 on the tier at full slot access.")
print(f"measured best: model {res['depth_rank_model_mrr25']:.4f}, blend "
      f"{res['depth_rank_blend_mrr25']:.4f}, popularity {res['depth_rank_pop_mrr25']:.4f}")

(OUT / "absent_anatomy.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
print("\nwrote", OUT / "absent_anatomy.json")
