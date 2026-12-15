"""TASK_ABSENT measurement: anatomy of the absent bucket + the size of the three named rescues.

Instruments (all leak-free):
  A. v66 SIM, 694 molecules       -> stage anatomy, the 4 absent molecules, cap sensitivity.
  B. hardbench, 2,932 leak-free   -> cap-vs-order decomposition at the 60 candidate cap.
  C. big_depth, 100 timsTOF class-3 truths -> the deep tier: window size + rank histograms.
  D. adduct1 run artefacts        -> formula/adduct re-voting, measured.

Writes: analysis/deepseek/work/absent/anatomy_tables.txt
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

R = pathlib.Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"
OUT = W / "absent"
OUT.mkdir(parents=True, exist_ok=True)

L = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    L.append(s)


def boot_ci(v, fn, n=4000, seed=0):
    v = np.asarray(v, float)
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    b = np.array([fn(v[i]) for i in idx])
    return float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def rate_ci(x, n=None):
    x = np.asarray(x, float)
    return boot_ci(x, lambda a: float(np.mean(a)))


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    ph = k / n
    d = 1 + z * z / n
    c = ph + z * z / (2 * n)
    s = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n))
    return (max(0.0, (c - s) / d), min(1.0, (c + s) / d))


# =====================================================================================
# A. SIM
# =====================================================================================
p("=" * 100)
p("A. v66 SIM (694 molecules, 6 disjoint shards, leak-free, the real 0.51x code)")
p("=" * 100)

S = pd.read_parquet(W / "budget/sim_ranks.parquet")
T = pd.read_parquet(W / "budget/sim_truth.parquet")
Rr = pd.read_parquet(W / "budget/sim_rank_rows.parquet")

tt = Rr[Rr.is_truth == 1].copy()
p(f"molecules {len(S)} | candidate rows {len(Rr)} | rows/mol {len(Rr)/len(S):.1f}"
  f" | truth rows {len(tt)} | molecules with no truth row {len(S)-len(tt)}")

p("\nA1. where the truth sits in the *pre-rerank* fused order (the 25-cap is applied here):")
for k in (5, 10, 15, 20, 25, 30, 40, 100):
    n = int((tt.fused_rank <= k).sum())
    p(f"   fused_rank <= {k:>3}: {n:>3} / {len(tt)}  ({n/len(tt)*100:5.1f} %)")

p("\nA2. cap sensitivity: how many truths are LOST at each cap (before the rerank):")
fused_lost = {k: int((tt.fused_rank > k).sum()) for k in (10, 25, 40, 60)}
p("   truths with fused_rank > cap: " + ", ".join(f"cap {k}: {v}" for k, v in fused_lost.items()))
p("   -> the SIM's candidate cut is not binding: 689/690 truths are inside the fused top 25,")
p("      the single exception (m_s934b5, fused 30) is recovered by the rerank to rank 6.")

p("\nA3. which channel ranks the truth highest (v = vector/spectrum, e = engine, pc = PubChem tier):")
best = tt[["v_rank", "e_rank", "pc_rank"]].astype(float).min(axis=1)
which = tt[["v_rank", "e_rank", "pc_rank"]].astype(float).idxmin(axis=1)
p(which.value_counts().to_string())
p(f"   best-channel rank: median {best.median():.0f}, p95 {best.quantile(.95):.0f}, max {best.max():.0f}")
p(f"   v_rank  <=1: {(tt.v_rank.astype(float)<=1).mean():.3f}   <=5: {(tt.v_rank.astype(float)<=5).mean():.3f}"
  f"   ==99 (absent from channel): {(tt.v_rank.astype(float)>=99).mean():.3f}")
p(f"   e_rank  <=5: {(tt.e_rank.astype(float)<=5).mean():.3f}   ==99: {(tt.e_rank.astype(float)>=99).mean():.3f}")
p(f"   pc_rank <=25: {(tt.pc_rank.astype(float)<=25).mean():.3f}  ==99: {(tt.pc_rank.astype(float)>=99).mean():.3f}")

p("\nA4. how far the truth is from the cut line (fused score of the rank-25 candidate minus the truth's):")
rows = []
for (mid, shard), g in Rr.groupby(["mid", "shard"]):
    tr = g[g.is_truth == 1]
    if not len(tr):
        continue
    c25 = g[g.final_rank == 25]
    rows.append(dict(mid=mid, shard=shard, truth_fused=float(tr.fused_rank.iloc[0]),
                     truth_score=float(tr.fused_score.iloc[0]),
                     s25=float(c25.fused_score.iloc[0]) if len(c25) else np.nan))
G = pd.DataFrame(rows)
G["gap"] = G.s25 - G.truth_score
p(f"   n {len(G)} | gap (s25 - truth) median {G.gap.median():.4f}  "
  f"[{G.gap.quantile(.05):.4f}, {G.gap.quantile(.95):.4f}]  positive (= truth BELOW the cut) {(G.gap>0).sum()}")
p(f"   score range across all candidate rows: {Rr.fused_score.min():.4f} .. {Rr.fused_score.max():.4f}")
p("   -> not one truth is below the cut line in the SIM; the 2-5 bucket is a reranking problem,")
p("      not a cut problem. A cap change cannot move any SIM truth.")

p("\nA5. the 4 absent SIM truths (no truth row at all):")
absent = S[S["rank"] <= 0][["mid", "shard", "src"]]
T2 = T.merge(absent, on=["mid", "shard"])
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
pm = pd.read_parquet(R / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet")
pm["formula"] = pm.formula.astype(str)
pm["mass"] = pd.to_numeric(pm["mass"], errors="coerce")
wins = {f: np.sort(g["mass"].dropna().values.astype(float))
        for f, g in pm.groupby("formula", sort=False)}
pm_keys = set(pm.key.astype(str))
pm_smiles = set(pm.smiles.astype(str))

mech = []
for r in T2.to_dict("records"):
    m = Chem.MolFromSmiles(str(r["smiles"]))
    f = CalcMolFormula(m) if m else None
    mw = ExactMolWt(m) if m else np.nan
    cand = Rr[(Rr.mid == r["mid"]) & (Rr.shard == r["shard"])]
    forms = sorted(set(cand.formula.dropna())) if len(cand) else []
    in_f = f in forms
    a = wins.get(f)
    nwin = None
    if a is not None and np.isfinite(mw):
        tol = mw * 10e-6
        nwin = int(np.searchsorted(a, mw + tol, "right") - np.searchsorted(a, mw - tol, "left"))
    if len(cand) == 0:
        why = "not generated (zero candidate rows: formula absent from every adduct window)"
    elif not in_f:
        why = "wrong formula (no candidate carries the truth's formula)"
    else:
        why = "right formula, wrong structure (truth not among the same-formula candidates)"
    mech.append(dict(mid=r["mid"], src=r["src"], key=r["key"], formula=f, mass=mw,
                     n_cand=len(cand), n_cand_formulas=len(forms), truth_formula_generated=in_f,
                     in_pool_key=str(r["key"]) in pm_keys, in_pool_smiles=str(r["smiles"]) in pm_smiles,
                     pool_window_10ppm=nwin, mechanism=why))
    p(f"   {r['mid']} src={r['src']} {f} {mw:8.2f}  cands={len(cand):>2}  cand formulas={len(forms):>2}"
      f"  truth formula generated={in_f}  pool key={str(r['key']) in pm_keys}"
      f"  pool window(+-10ppm)={nwin}")
    p(f"        -> {why}")
M = pd.DataFrame(mech)
p("\n   mechanism counts:")
p(M.mechanism.value_counts().to_string())
p(f"   absent rate {len(M)}/{len(S)} = {len(M)/len(S)*100:.2f} %  Wilson 95 % CI "
  f"[{wilson(len(M), len(S))[0]*100:.2f}, {wilson(len(M), len(S))[1]*100:.2f}] %")
M.to_parquet(OUT / "absent_four_mechanism.parquet", index=False)

# =====================================================================================
# B. hardbench — cap vs order
# =====================================================================================
p("\n" + "=" * 100)
p("B. hardbench (2,932 leak-free molecules, 710 k pool window, CAP = 60 by the v19 engine proxy)")
p("=" * 100)

b = pd.read_parquet(R / "work/hardbench/baseline_ranks.parquet")
cut = b[~b.truth_in_cap]
p(f"truths inside the 60-cap {int(b.truth_in_cap.sum())} | cut {len(cut)} "
  f"({len(cut)/len(b)*100:.2f} %, Wilson [{wilson(len(cut), len(b))[0]*100:.2f}, {wilson(len(cut), len(b))[1]*100:.2f}] %)")
p(f"cut set: stratum {cut.stratum.value_counts().to_dict()} | "
  f"n_window median {cut.n_window.median():.0f} (p10 {cut.n_window.quantile(.1):.0f}, max {cut.n_window.max():.0f})")
p(f"cut set truth_win_rank (its position in the engine order): median {cut.truth_win_rank.median():.0f}"
  f"  p25 {cut.truth_win_rank.quantile(.25):.0f}  p75 {cut.truth_win_rank.quantile(.75):.0f}"
  f"  max {cut.truth_win_rank.max():.0f}")

p("\nB1. histogram of the truth's position in the order (all 2,932):")
edges = [1, 5, 25, 60, 100, 200, 500]
lab = ["1-5", "6-25", "26-60", "61-100", "101-200", "201-500"]
h = pd.cut(b.truth_win_rank, edges, labels=lab, right=True).value_counts().reindex(lab)
for k, v in h.items():
    p(f"   window rank {k:>8}: {int(v):>5} ({v/len(b)*100:5.2f} %)")

p("\nB2. CAP vs ORDER. If the cap were raised, the truth enters at its own order position.")
for cap in (60, 100, 150, 200, 300, 500, 1000):
    adm = int((b.truth_win_rank <= cap).sum())
    top25 = int((b.truth_win_rank <= 25).sum())
    p(f"   cap {cap:>4}: admits {adm:>5} truths; of those in the top 25 under the SAME order {top25:>5}"
      f"   -> widening the cap alone moves {top25 - 2842 if cap >= 60 else 0:+d}")
p("   -> the cap is not the binding constraint: every cut truth sits at order position 61-466, so an")
p("      unbounded cap still leaves it outside the top 25. Widening adds candidates and no truth.")

p("\nB3. it is the ORDER that is wrong. On the 90 cut truths, other scorers versus the engine order:")
for e in ("rr8", "frag_def", "pop", "rr8_fused", "rr8_fused_ens", "nn_ens", "eng", "nn"):
    v = cut[e].astype(float)
    p(f"   {e:14s} rank <= 25: {(v<=25).mean():.3f}   <= 40: {(v<=40).mean():.3f}"
      f"   == 61 (not in the capped list): {(v>=61).mean():.3f}")
p("   NOTE rr8 is public-LightGBM and these truths are competition-train structures, so its 0.689 is")
p("        leak-inflated. frag_def is a spectrum/loss-consistency score, not trained on structures.")
p("   CAUTION the cut-set ranks are computed inside the 61-row capped list + truth, so they are an")
p("        upper bound: the 60-400 rival structures the cap discarded are not in that list.")

p("\nB4. conditional rerank of the truths that ARE admitted (top-25 rate by order band, in-cap truths):")
cap_ = b[b.truth_in_cap].copy()
for lo, hi in ((1, 5), (6, 20), (21, 40), (41, 60)):
    d = cap_[(cap_.truth_win_rank >= lo) & (cap_.truth_win_rank <= hi)]
    if not len(d):
        continue
    line = f"   order {lo:>2}-{hi:>2}  n {len(d):>4}  "
    for e in ("frag_def", "rr8_fused_ens", "nn_ens"):
        v = d[e].astype(float)
        lo_ci, hi_ci = rate_ci((v <= 25).astype(float).values)
        line += f"{e} {(v<=25).mean():.2f} [{lo_ci:.2f},{hi_ci:.2f}]  "
    p(line)

# =====================================================================================
# C. big_depth — the deep tier
# =====================================================================================
p("\n" + "=" * 100)
p("C. big_depth: 100 timsTOF class-3 truths (not in any store, in the pool) in the PubChem tier")
p("=" * 100)

bd = json.loads((W / "big_depth_bench.json").read_text(encoding="utf-8"))
B = pd.DataFrame(bd["rows"])
WW = pd.read_parquet(W / "big_depth_windows.parquet")
p(f"n {len(B)} | window rows median {WW.n_rows.median():.0f} (p10 {WW.n_rows.quantile(.1):.0f},"
  f" p90 {WW.n_rows.quantile(.9):.0f}) | window unique keys median {WW.n_keys.median():.0f}")
p(f"found in the tier: {WW.found.sum()}/{len(WW)}")

for c in ("rank_pop", "rank_model", "rank_blend"):
    v = B[c].astype(float).values
    p(f"\n   {c}: median {np.median(v):.0f}  p10 {np.percentile(v,10):.0f}  p90 {np.percentile(v,90):.0f}")
    for k in (25, 60, 200, 500, 2000):
        f = float((v <= k).mean())
        lo, hi = rate_ci((v <= k).astype(float))
        p(f"      top {k:>4}: {f:.3f}  [{lo:.3f}, {hi:.3f}]")

p("\nC1. rank histogram (rank_pop / rank_blend), bins of the window:")
edges = [1, 25, 60, 200, 500, 2000, 10 ** 9]
lab = ["1-25", "26-60", "61-200", "201-500", "501-2000", ">2000"]
for c in ("rank_pop", "rank_model", "rank_blend"):
    h = pd.cut(B[c].astype(float), edges, labels=lab, right=True).value_counts().reindex(lab)
    p(f"   {c:11s} " + "  ".join(f"{k}:{int(v):>3}" for k, v in h.items()))

p("\nC2. window size vs success (does a per-window-size cap have anything to work with?):")
B2 = B.merge(WW[["key", "n_rows", "n_keys"]], on="key", how="left")
qs = B2.n_rows.quantile([0, .25, .5, .75, 1.0]).values
B2["wbin"] = pd.cut(B2.n_rows, np.unique(qs), include_lowest=True)
for wb, g in B2.groupby("wbin", observed=True):
    p(f"   window {int(g.n_rows.min()):>6}-{int(g.n_rows.max()):>6}  n {len(g):>3}"
      f"   pop<=60 {float((g.rank_pop<=60).mean()):.2f}   blend<=60 {float((g.rank_blend<=60).mean()):.2f}"
      f"   blend<=200 {float((g.rank_blend<=200).mean()):.2f}   median blend rank {g.rank_blend.median():.0f}")
r = np.corrcoef(np.log(B2.n_rows.astype(float)), np.log(B2.rank_blend.astype(float)))[0, 1]
p(f"   corr(log window rows, log blend rank) = {r:.3f}  (n {len(B2)})")

p("\nC3. board size of the best measured tier rescue (the only one with a real measurement):")
m25 = float(np.mean(np.where(B.rank_blend.astype(float) <= 25, 1 / B.rank_blend.astype(float), 0)))
mrr_all = float(np.mean(1 / B.rank_blend.astype(float)))
l, h = boot_ci(B.rank_blend.astype(float).values, lambda a: float(np.mean(np.where(a <= 25, 1 / a, 0))))
p(f"   MRR@25 of rank_blend on the tier = {m25:.4f} [{l:.4f}, {h:.4f}]; MRR (all depths) = {mrr_all:.4f}")
p(f"   absent share 0.388 x MRR@25 = +{0.388*m25:.4f} if all 25 output slots were tier candidates")
p(f"   with the frozen 5-slot channel the measured deliverable is +0.0048 (big_depth)")

# =====================================================================================
# D. adduct / formula
# =====================================================================================
p("\n" + "=" * 100)
p("D. formula / adduct (adduct1 artefacts + SIM top-1 formula errors)")
p("=" * 100)
g = json.loads((W / "adduct1_gain.json").read_text(encoding="utf-8"))["pooled"]
p(f"adduct1 pooled over 18 runs: molecules {g['mols']}  top1 right {g['top1_ok']}"
  f"  top1 wrong formula {g['top1_wrong_formula']} ({g['top1_wrong_formula']/g['mols']*100:.2f} %)"
  f"  wrong formula but truth mass within 10 ppm {g['wrong_formula_mass_within_10']}")
p(f"   re-voting FIRES {g['fire']} times, truth lands in 2-5 {g['fire_truth_in_2_5']} times,"
  f" MRR gain {g['fire_truth_in_2_5_gain']}  -> {g['fire']/g['mols']*100:.2f} %"
  f"  Wilson [{wilson(g['fire'], g['mols'])[0]*100:.2f}, {wilson(g['fire'], g['mols'])[1]*100:.2f}] %")
tr = json.loads((W / "adduct1_train.json").read_text(encoding="utf-8"))
p(f"   train: {tr['molecules']} structures, {tr['multi_adduct_frac']*100:.1f} % carry >1 adduct,"
  f" {tr['all_adducts']['fit_10ppm_frac']*100:.1f} % of all known-shift adducts fit within 10 ppm"
  f" ({tr['all_adducts']['n']-tr['all_adducts']['fit_10ppm']} miss) -> wrong-shift population"
  f" {(1-tr['all_adducts']['fit_10ppm_frac'])*100:.1f} %")
p("   -> the addressable wrong-formula/adduct population is ~2-3 %, and re-voting recovers 4 of 1,960.")

# =====================================================================================
# E. rescue summary
# =====================================================================================
p("\n" + "=" * 100)
p("E. the three named rescues, sized")
p("=" * 100)
p("R1 per-window-size cap      : 0 truths. The cap is not binding; the order is. On hardbench every")
p("                             cut truth sits at order 61-466, so an unbounded cap still leaves it")
p("                             outside the top 25 (entry count 0/90). SIM: 689/690 inside fused 25.")
p("R2 formula-level adduct vote: fires 4/1,960 (0.20 %, CI 0.06-0.52 %), MRR gain 0.000 (2 truths at 2-5).")
p("R3 two-pass retrieval       : = big_depth deep tier. Best held-out spectrum model reaches top-60")
p("                             18 % and top-200 35 % (vs popularity 4 %/7 %), MRR@25 0.030")
p("                             [+0.000, +0.061] -> board +0.0115 headline / +0.0048 through the 5 slots.")

(OUT / "anatomy_tables.txt").write_text("\n".join(L), encoding="utf-8")
print("\nwrote", OUT / "anatomy_tables.txt")
