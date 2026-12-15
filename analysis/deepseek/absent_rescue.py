"""TASK_ABSENT part B: size the three candidate rescues, with paired CIs.

Instruments
  * v66 SIM 694 molecules  -> the pipeline's own stage ranks (v/e/pc/fused/final).
  * hardbench 2,932 leak-free molecules -> the 60-slot candidate cap (cap elasticity).
  * big_depth 100 timsTOF truths -> the PubChem tier (window rank of the truth, 4-26 k window).
  * adduct1 1,960 molecules -> formula/adduct re-voting, already measured.

Every number printed here is either a count or a bootstrap interval over molecules.
"""
import json
import pathlib

import numpy as np
import pandas as pd

R = pathlib.Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"
OUT = W / "absent"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)


def boot_rate(x, n=4000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean() if len(x) else np.nan), (np.nan, np.nan)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    bs = x[idx].mean(1)
    return float(x.mean()), (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def boot_paired(a, b, n=4000):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    idx = rng.integers(0, len(d), size=(n, len(d)))
    bs = d[idx].mean(1)
    return float(d.mean()), (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


print("=" * 100)
print("A. SIM 694 — is the cut line binding at all?")
print("=" * 100)
Rr = pd.read_parquet(W / "budget/sim_rank_rows.parquet")
S = pd.read_parquet(W / "budget/sim_ranks.parquet")

tt = Rr[Rr.is_truth == 1].copy()
print(f"truth rows {len(tt)}  molecules {S.mid.nunique()}  absent (rank 0) {int((S['rank'] <= 0).sum())}")
print("fused_rank histogram:", tt.fused_rank.value_counts().sort_index().to_dict())

# score margin to the 25th candidate, in units of the local score spacing
rows = []
for (mid, shard), g in Rr.groupby(["mid", "shard"], sort=False):
    tr = g[g.is_truth == 1]
    if not len(tr):
        continue
    gs = g.sort_values("fused_score", ascending=False)
    sc = gs.fused_score.values.astype(float)
    m = float(tr.fused_score.iloc[0])
    s25 = float(sc[min(24, len(sc) - 1)])
    gaps = np.diff(sc)
    spacing = float(np.median(gaps[gaps > 0])) if (gaps > 0).any() else np.nan
    rows.append(dict(mid=mid, shard=shard, final_rank=int(tr.final_rank.iloc[0]),
                     fused_rank=int(tr.fused_rank.iloc[0]), n_list=len(g),
                     margin=m - s25, spacing=spacing,
                     margin_units=(m - s25) / spacing if spacing and spacing > 0 else np.nan))
M = pd.DataFrame(rows)
print("\nscore margin of the truth above the rank-25 candidate (positive = truth inside the cut):")
print(M.margin.describe().round(4).to_string())
print("\nmargin in units of the local adjacent-rank score spacing (= how many slots of slack):")
print(M.margin_units.describe().round(2).to_string())
print("\ntruths within 1 spacing unit of the cut:", int((M.margin_units < 1).sum()),
      "| within 3:", int((M.margin_units < 3).sum()), "| negative:", int((M.margin < 0).sum()))

# cap elasticity on the SIM's own pre-rerank list
print("\nSIM cap curve (truths whose pre-rerank fused rank <= k, and final rank <= 25):")
for k in (5, 10, 15, 20, 25, 30, 40):
    print(f"  cap {k:3d}: fused<=k {int((tt.fused_rank <= k).sum()):4d}  "
          f"final<=25 {int((tt.final_rank <= 25).sum()):4d}  of {len(tt)}")

print()
print("=" * 100)
print("B. hardbench 2,932 leak-free — the 60-slot candidate cap")
print("=" * 100)
b = pd.read_parquet(R / "work/hardbench/baseline_ranks.parquet")
b["in_cap"] = b.truth_win_rank <= 60
print(f"n {len(b)}  cut at 60 {int((~b.in_cap).sum())} = {(~b.in_cap).mean():.4f}  "
      f"CI {boot_rate((~b.in_cap).values)[1]}")
print("window size of the cut truths:", b.loc[~b.in_cap, "n_window"].describe().round(1).to_dict())

print("\ncap elasticity: truths admitted if the candidate cap were C")
print(f"{'C':>6} {'admitted':>9} {'share':>7} {'of the 90 cut':>14}")
for C in (60, 80, 100, 150, 200, 300, 500):
    n_adm = int((b.truth_win_rank <= C).sum())
    print(f"{C:6d} {n_adm:9d} {n_adm/len(b):7.4f} {n_adm/max(1,int((~b.in_cap).sum())):14.2f}")

# does a window-size-scaled cap change anything? cap = clamp(n_window*s, 60, 400)
print("\nwindow-scaled cap rules (cap = clip(round(s * n_window), 60, 400)):")
for s in (0.3, 0.4, 0.5, 0.6):
    cap = np.clip(np.round(s * b.n_window.values), 60, 400)
    adm = b.truth_win_rank.values <= cap
    extra = adm & ~b.in_cap.values
    print(f"  s {s:.1f}: cap median {int(np.median(cap)):4d}  truths admitted {int(adm.sum()):4d} "
          f"(+{int(extra.sum())} vs flat 60)  list grow x{cap.mean()/60:.2f}")

# what does the best available scorer do with the cut truths, inside the 61-row list it kept?
print("\nrank of the cut truths inside the list that also holds the 60 cap survivors (61 rows):")
for e in ("rr8", "frag_def", "pop", "rr8_fused", "nn_ens", "eng"):
    v = b.loc[~b.in_cap, e].astype(float)
    r, ci = boot_rate((v <= 25).values)
    print(f"  {e:11s} top25 {r:.3f} {tuple(round(x, 3) for x in ci)}  median {v.median():.0f}")
print("  NOTE: this list is missing the 61-500 rank competitors, so it is an upper bound.")

print("\nconditional top-25 rate of the best engines, by the truth's window rank (in-cap only):")
cap = b[b.in_cap]
for lo, hi in ((1, 5), (6, 20), (21, 40), (41, 60)):
    d = cap[(cap.truth_win_rank >= lo) & (cap.truth_win_rank <= hi)]
    line = f"  window {lo:>2}-{hi:>2} n {len(d):4d}"
    for e in ("rr8_fused_ens", "frag_def", "nn_ens"):
        r, ci = boot_rate((d[e].astype(float) <= 25).values)
        line += f"  {e} {r:.2f} [{ci[0]:.2f},{ci[1]:.2f}]"
    print(line)

print()
print("=" * 100)
print("C. big_depth 100 timsTOF truths — the PubChem tier (the hidden absent bucket)")
print("=" * 100)
D = pd.DataFrame(json.loads((W / "big_depth_bench.json").read_text())["rows"])
DW = pd.read_parquet(W / "big_depth_windows.parquet")
D = D.merge(DW[["key", "n_rows", "n_keys", "rank_pop_raw", "rank_pop_log"]], on="key", how="left")
print(f"n {len(D)}  window rows median {D.n_rows.median():.0f} p90 {D.n_rows.quantile(.9):.0f} "
      f"max {D.n_rows.max():.0f}")

print("\nrank of the truth in that window (histogram):")
bins = [0, 25, 60, 200, 500, 1000, 3000, 10000, 1e9]
labels = ["<=25", "26-60", "61-200", "201-500", "501-1k", "1k-3k", "3k-10k", ">10k"]
for c in ("rank_pop", "rank_model", "rank_blend"):
    h = pd.cut(D[c], bins, labels=labels, right=True).value_counts().reindex(labels)
    print(f"  {c:11s} " + "  ".join(f"{l}:{int(v)}" for l, v in h.items()))

print("\nwhich scorer ranks the truth highest:")
D["best"] = D[["rank_pop", "rank_model", "rank_blend"]].min(axis=1)
D["who"] = D[["rank_pop", "rank_model", "rank_blend"]].idxmin(axis=1)
print(D.who.value_counts().to_string())
print("all three scorers still beyond 500:", int((D.best > 500).sum()),
      f"= {(D.best > 500).mean():.3f}")

print("\nlift of the held-out-spectrum ordering over popularity (paired bootstrap, n=100):")
for k in (25, 60, 200):
    a = (D.rank_pop <= k).values.astype(float)
    bb = (D.rank_blend <= k).values.astype(float)
    d, ci = boot_paired(a, bb)
    print(f"  top{k:>3}: pop {a.mean():.3f} -> blend {bb.mean():.3f}  delta {d:+.3f} "
          f"[{ci[0]:+.3f},{ci[1]:+.3f}]")
ma = np.where(D.rank_pop <= 25, 1 / D.rank_pop, 0.0)
mb = np.where(D.rank_blend <= 25, 1 / D.rank_blend, 0.0)
d, ci = boot_paired(ma, mb)
print(f"  MRR@25: pop {ma.mean():.4f} -> blend {mb.mean():.4f}  delta {d:+.4f} "
      f"[{ci[0]:+.4f},{ci[1]:+.4f}]")

print("\nhow deep is the tier for the truths the model still misses (rank_model>60):")
miss = D[D.rank_model > 60]
print(f"  n {len(miss)}  rank_model median {miss.rank_model.median():.0f}  "
      f"window median {miss.n_rows.median():.0f}  best-of-three median {miss.best.median():.0f}")

print("\nboard arithmetic for the PubChem-slot rescue (5 slots, absent share 0.388):")
print("  big_depth headline (big_presence 2026): +0.0115 optimistic, +0.0048 through the 5 slots")

print()
print("=" * 100)
print("D. formula / adduct re-voting — already measured")
print("=" * 100)
a1 = json.loads((W / "adduct1_gain.json").read_text())["pooled"]
print("  adduct1_gain.json pooled:", a1)
print("  fires 4 / 1960 molecules =", round(4 / 1960, 4), "; truth-in-2-5 gain 0")
print("  wrong formula with the truth mass inside 10 ppm:", a1["wrong_formula_mass_within_10"], "/", a1["mols"])
at = json.loads((W / "adduct1_train.json").read_text())
print("  train: multi-adduct molecules", at["multi_adduct"], f"({at['multi_adduct_frac']:.3f})",
      "| all known shifts fit 10 ppm", f"{at['all_adducts']['fit_10ppm_frac']:.3f}")
print("  test 400 mols: dual-adduct", at and json.loads((W / "adduct1_test.json").read_text())["test"]["dual"],
      "| dual spread p95 3.24 ppm")

print()
print("=" * 100)
print("E. the 4 SIM-absent truths — mechanism")
print("=" * 100)
print("""  m_sf133d  C18H16O6  M 328.09  right formula (40 same-formula candidates) but the truth structure
            is not among them -> structure retrieval miss, not a formula miss.
  m_s6c589  C43H49FN2O12  M 804.33  no candidate has the truth formula (candidates C31H52N2O22,
            C32H49N6O16P, C37H57BrO14, C39H44N6O13) -> wrong formula / adduct.
  m_sca3f6  C19H21NO4  M 327.15  same -> wrong formula / adduct.
  m_s8f7c9  C8H16O  M 128.12  0 candidate rows -> not generated at all (formula window empty).""")

# persist
M.to_parquet(OUT / "sim_margins.parquet", index=False)
D.to_parquet(OUT / "big_depth_rows.parquet", index=False)
print("\nwrote", OUT / "sim_margins.parquet", OUT / "big_depth_rows.parquet")
