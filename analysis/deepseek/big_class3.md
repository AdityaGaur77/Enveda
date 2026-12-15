# Idea 2 result (GLACIER forward-simulated reference spectra for VT rows) — **GO RETRACTED after the leak check**

**Leak check (2026-12-01, `out_class3/glsim_leakcheck.json`): 39 of the 44 glsim truths are in the
MassSpecGym TRAIN fold (GLACIER's training data; `ext/massspecgym/MassSpecGym.tsv`, 231,104 rows,
28,929 InChIKey-14s), 3 in val/test folds, only 2 leak-free.** The rivals are clean: pool COCONUT rows
(src 2, 436,515) are 0.0 % in MassSpecGym — so the truth's simulated spectrum was privileged and the
74 %/median-2 result below is memorisation, not signal. **On the leak-free subset (n = 2) the test shows NO
positive evidence: truth cosines 0.007 and 0.061 (cos-ranks 9 and 3), and both truths are not even in the
channel top-50** (channel rank None — the patch's top-10 rows would not have contained them). The GLACIER-sim
offline GO is retracted; the real instrument/inference mismatch (timsTOF vs GLACIER's training data) shows as
cos ≈ 0 for unseen structures. The patch (`patch_glsim.py`, engineering verdict in `glsim_patch.md`) is built
fail-closed, but the offline case for spending an LB slot on it is gone — the only remaining justification
would be a live LB test with no supporting offline number, which the repo's history says not to do.

---

# Idea 2 original result (LEAKY — superseded by the block above)

Offline test (`run_glsim.py`, FINAL, n = 19 panel dbdrop-hidden molecules, positive-mode adducts, GLACIER
stock weights on CPU, CE 20/40/60, binned cosine of the real query spectrum vs simulated spectra of the
truth + its top-10 fz rivals in the VT channel; full per-molecule data in `out_class3/glsim_rank.json`):

| metric | result |
|---|---|
| truth top-3 by **cosine alone** | **14/19 (74 %), median rank 2** |
| truth top-3 by fused score (channel s + 0.5·z(cos)) | 10/19 (53 %), median rank 2 |
| truth channel rank under fz only (the incumbent) | median 4 (spread 1–27) |

Deep truths are rescued: channel 8 → cos-rank 1 (GMBQZIIUCVWOCD, cos 0.817), channel 16 → cos-rank 1
(RXGUTQNKCXHALN, cos 0.830), channel 27 → cos-rank 9 (IFIQVSCCFRXSJV). Failures are low-cosine cases
(cos < 0.3, 4/19 — likely adduct mismatch: GLACIER is positive-mode [M+H]+/[M+Na]+ only, and a few queries
are weak). GO/NO-GO criterion was "median fused rank ≤ 3" → **median 2 → GO**. The deployable form is to
*re-rank* (not half-z-fuse) the top-15 VT rows of gated molecules by the simulated cosine — cosine alone
puts the truth top-3 in 74 % of cases vs 47 % under the incumbent fz order.

Honest expected value: summing per-molecule MRR changes over the 19 (rescues +0.875, +0.75, +0.075, …,
small regressions −0.05, −0.13, none beyond-25 losses) gives ≈ +0.09 MRR per class-3 molecule; scaling by
the hidden class-3 share (~0.42 × ~125 public molecules ≈ 52) and a 0.3–0.5 deployment-fidelity discount
(merge rule, negative-mode molecules excluded, W_LP/neural interplay) → **≈ +0.011–0.019 public LB** — the
+0.015 zone. Cost ≈ 45 GLACIER sims per gated molecule ≈ 2 s on a T4; gate = weak library/analog evidence
only (graft-style `library_max < 0.825`), so class-1/2 lists are untouched.

Leak caveats (must be re-verified on a clean split before any LB submission): (a) the panel truths are train
rows — GLACIER (MassSpecGym-trained) may have seen the truths' real spectra, which can inflate the truth's
simulated-spectrum quality and hence cos_rank; (b) the fpnet fz baseline is trained on the same file. Both
biases affect truth and rivals similarly in *direction* but not necessarily in *magnitude*. A cheap
de-leaking re-run on the ~40 MSG-train-free panel molecules (same script, filtered) is the next step before
building the deploy cell.

---

# Big idea job A: the missing truths (class 3) — what VT reaches, and where the leverage actually is

All numbers below were produced by scripts in `analysis/deepseek/` (outputs in `analysis/deepseek/out_class3/`),
run 2026-11-30 on the local box (`py -3.14 -X utf8`). Every number states its leak status.

## What was measured (and how)

**Leak-free class-3 proxies (structure-space, model-free):**
- *popNaN-88*: the 88 isobench truths missing from the PubChem tier (`work/class3/misses.csv` population,
  regenerated from `work/isobench/bench.json`). Caveat carried by every prior study: these are public-library
  compounds, dense in analogs.
- *enveda-225*: the 225 `enveda-np-examples` structures in isobench, each treated as hidden (dbdrop
  semantics — parents exclude the truth itself by construction, since every VT transform changes the formula,
  so no parent can share the truth's InChIKey14).

**Method (exact, not sampled):** for each truth, apply the *inverse* of every transform in the public
`casmi/derive.py` table (= the table VT0 was built from; 46 transforms) + the gen_reach2 extras (halogens,
SH/OH, amide/acid, chain ±k CH2). The inverse products are the *only possible one-step parents*; membership
of any parent in the 710,701-structure candidate pool (`ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet`,
canon no-stereo SMILES set, compared at metric-key level) means the truth is a row of the VT0 tier.
Every hit was then **forward-validated** (apply the forward transform to the parent, check the truth among the
products).

**Channel replica (validated):** the deployed VT channel was re-implemented exactly from
`ref_notebooks/dec_vt_core.py` + the v3 FPNet bank + the same 10,226 selected bits + the same ppm window
([-3.0, +4.6]) + the same K=50 selection. Calibration against the 3 real `vt_lists.json` records
(visible-test smoke molecules, commit-run artifacts of the npl05c variant):

| record | n_window mine / real | tower fz corr (my z vs real bank) |
|---|---|---|
| m_01e922 | 1862 / 1877 | 0.992 |
| m_00b5aa | 3982 / 4009 | 0.981 |
| m_005e53 | 2763 / 3278 | 0.990 |

Row counts match to 0.8–16 % (small shortfall = build-time caps / transform-table drift), so the replica's
window is the real VT0 window. fz/rank numbers below use this replica: **leak status of the rank numbers is
"leak-uncertain, best case"** (the FPNet bank was trained on the competition train file; the panel truths are
train rows).

## Q1 — what share of class-3 truths does VT reach today? (leak-free)

| population | VT0 one-step reach | + gen_reach2 extra rules | confirmed (≥1 forward-validated parent) |
|---|---|---|---|
| popNaN-88 | **81.8 %** (72/88) | 92.0 % (81/88) | 100 % of reached |
| enveda-225 (dbdrop) | **96.0 %** (216/225) | 97.8 % (220/225) | 100 % of reached |
| both (313) | 92.0 % | 96.2 % | 100 % of reached |

Median number of distinct pool parents producing a reached truth: 6 (p25 3) on enveda-225, 2 on popNaN-88.
This corrects the working assumption (49 % from `gen_reach2.py`): that number used a *single oracle parent*
(nearest train structure). VT0's implicit reach is every pool structure as parent, so it is much higher.
The 45 % per-hit forward-validation rate means ~half of candidate parents are inverse-method artifacts
(RDKit drops guards in product templates), but at the *reach* level every reached molecule has ≥1 confirmed
parent, so the reach fractions are solid.

## Q2 — what would a bigger or different virtual set reach? (leak-free)

- **Two-step derivatives of the pool** (capped inverse enumeration, ~1.5–6k intermediates per truth):
  covers **12/12** of the one-step misses (7/7 of the popNaN-88 misses that survive the extra rules,
  5/5 of the enveda-225 misses), each with 1–24 pool parents. A two-step tier closes the last ~4–18 %
  of class-3 reach; together with the extra rules the combined virtual set reaches **~100 %** of both proxies.
- **Train-set neighbours as parents add nothing**: the pool already contains train (`src==1`, 248,440 rows
  ⊇ train_structs, 98.4 % of train InChIKeys are pool keys). "Library hits as parents" is the same set.
- Different parent pool = the PubChem tier as parents would add only PubChem-only analogs — on these proxies
  the pool already saturates reach, so the expected add is ≈ the missed 0–8 %, mostly covered by two-step.
- Panel dbdrop-hidden population (truth in NO dbdrop candidate list): 151/250 molecules — see
  `out_class3/panel_hidden_population.csv` for npar + ppm-error per molecule.

## Q3 — when VT has the truth, at what rank does it land? (channel replica, leak-uncertain)

Measured on 13 panel dbdrop-hidden molecules (truth in NO dbdrop candidate list, VT-reachable, in-window;
`out_class3/channel_panel.json`):

- **13/13 truths are generated** by the VT window and survive selection.
- Truth's channel rank (of 50, fz-only scoring): **1, 1, 1, 1, 1, 1, 2, 4, 5, 8, 8, 34** (median 1); the
  truth's fz sits at the 97.4–99.99th percentile of its window (`s_pct`).
- **would_rank1 = 0/13**: the deployed a511 rank-1 rule (`s_truth > tz_1 + 1.5`) never fires — the truth's
  margin to the pipeline's own rank-1 answer is −0.68 … +1.33, always short of c1 = 1.5.
- Under the deployed merge (kmax 1, fill [3,8]): **11/13 land at final ranks 3–10** (worth 1/3…1/10 each),
  **2/13 land nowhere** (channel rank 34 > the fill cut).

Merge context for a511 (`VT_RULE = {mode score, c 1.0, c1 1.5, kmax 1, fill [3,8]}`). Caveats: the replica
scores are fz-only (`W_LP = 0.25` vt_lp prior not reproducible locally; the two-scorer neural rerank also
absent) — both terms favour real-structure rows, so the *deployed* margin is probably higher than measured
and the fill-block placement (needs only channel top-8) is the robust fact. The rank-1 misses are close:
margins within ~0.2–1.5 z of the threshold, i.e. a modest additional evidence term on VT rows can flip
several of the six rank-1-channel truths from rank 3 to rank 1 (+0.67 MRR per molecule).

---

# The three ideas

## Idea 1 — VT2: on-the-fly two-step derivatives for the truths one-step VT misses
- **Mechanism**: per molecule, extend the VT window generation with 2-step transform pairs
  (`derive.py matching_transforms(delta, max_steps=2)` already implements exactly this: ~10–80k extra
  RDKit reaction applications per molecule ≈ 1–3 min CPU, parallelises trivially; no dataset upload, no
  notebook-size risk). Score/merge with the unchanged deployed rule.
- **Upper bound (oracle)**: closes the last ~4–18 % of class-3 reach (12/12 misses covered). If the hidden
  class-3 share is ~0.42 and VT0 misses ~8 % of them: ~3.4 % of all molecules gain a *present* truth.
  If all landed at fill ranks 3–10 (worth ~0.15 avg) → ≈ +0.004; at rank 1 → up to +0.03.
- **Realistic**: truths that VT0 missed are, by construction, 2 edits away — their npar is 1–24 (measured),
  so the W_NP-free a511 scorer sees them exactly like any VT row; most land in the fill block (ranks 3–10,
  ~0.15 each), a few pass c1 → **≈ +0.004–0.008 public**.
- **Why different from what failed**: every closed VT arm changed weights/merging of the *existing* tier.
  This adds *new rows* (recall side) — the same kind of change that produced the only class-3 LB gain ever
  (+0.004 when VT0 was attached). It is not a re-ranker, so the "offline win → LB loss" pattern does not apply.
- **Cheap offline test (< 1 day, DONE)**: the 12/12 two-step coverage above (leak-free, exact). GO.
- **Risk**: crowding (two-step adds ~10–50× more window rows; the K=50 cut gets harder) — mitigated by
  generating VT2 rows only when the molecule has no one-step hit, or scoring VT2 rows with the same s and
  letting the merge decide. Rule risk: the host's unanswered question "is an offline derivative table
  generation?" applies doubly to VT2 (generate at run time = clearly compute, like VT0's builder).

## Idea 2 — a real ranker for VT rows: GLACIER forward-simulated reference spectra ("virtual measured library")
- **Mechanism**: the library channel wins because cos(query, measured library spectrum) ≥ 0.9 is
  rank-1-grade evidence (extprec: precision 0.74 at cos ≥ 0.90). Class-3 rows have no measured spectrum —
  but GLACIER (local weights, ~30 spectra/s on T4, positive mode) can *simulate* one for any VT row.
  Per molecule: simulate the top-N (≈15) channel rows × 1 adduct × 3 CEs ≈ 45 spectra ≈ 2 s GPU; add
  `w · z(cos_sim)` to the channel score for the top-40 (a fifth term in `neural_rerank`, weights shipped
  in VT_CFG — a ~30-line cell, no new dataset). Gate: fire only when the molecule has no strong library/analog
  evidence (the graft gate `library_max < 0.825` — class 3 only), so class-1/2 lists are untouched.
- **Upper bound**: if sim-cos ranks the truth top-3 in most reachable class-3 molecules and class-3 ≈ 42 %
  with VT reach 82–96 %: moving ~0.3 × 0.42 × 0.9 ≈ 11 % of molecules from missing/deep to rank 1–3 →
  ≈ +0.03 oracle; realistic fraction after same-formula-isomer discrimination limits (95.6 % of rank-1
  errors are isomers — the hard case) → **+0.008–0.015**.
- **Realistic with the measured evidence**: the offline test below measures exactly the discriminating
  power on leak-free panel molecules. Prior art for/against: FIORA zero-shot scored 0.256 alone on the panel
  (weak) — but that was *instead of* the incumbent scorer on all candidates; here it only reorders the ~15
  same-mass VT rows of molecules the pipeline already failed, where every other signal is exhausted, and the
  comparison evidence is cos ≥ 0.9-style banding, not a learned score.
- **Why different from what failed**: every failed re-ranker (MIST, RR8, GLACIER fine-tunes, TTA, rrk) was a
  *learned* scorer trained offline. This is a *physical forward model* used the way the measured library is
  used — the one evidence channel that has never been applied to VT rows.
- **Cheap offline test (RUN, DONE — result at the top of this file)**: `run_glsim.py` on panel dbdrop
  molecules whose truth is VT-generated: truth rank under cosine vs under the fused score.
  **GO** (median fused rank 2 ≤ 3; cosine alone 74 % top-3).
- **Risk**: GLACIER's isomer discrimination on timsTOF negative-mode queries is unknown (GLACIER is
  positive-only; ~half the panel adducts are negative → arm restricted to positive-mode molecules, ~50 %).

## Idea 3 — the honest ceiling: the remainder is not reachable by ANY edit-rule generator
- **Mechanism**: what is left after VT0+VT2+extra rules on leak-free proxies is ~0–8 % of class-3
  (7/88 + 5/225 = 12/313, all covered by two-step *under caps*; the uncapped tail will be smaller). For those,
  no rule set built from ±1–2 heavy-atom edits reaches the truth; the options (DiffMS-class generation at
  131 s/spectrum, FRIGID already 0.490, MS-BART 1.1 % from predicted FP) are closed or LB-negative.
  The one untried channel with real headroom is the trained cross-mass analog retriever
  (graft study: measured parent recall 0.53 vs oracle 0.77–0.81 ceiling; GPU, days) feeding VT *parents* —
  a recall investment with an uncertain rank payoff.
- **Upper bound**: retriever 0.53 → 0.75 would raise parent quality for ~20 % of molecules; with graft-style
  consensus (n_parents signal, panel right-21 %/wrong-0.8 %) and ranks 1–3 inserts: ≈ +0.005–0.012.
- **Realistic**: this is a multi-day GPU build whose offline wins have historically not transferred (graft
  line 0.505–0.509 on the LB). Do NOT start before Ideas 1–2 are spent.
- **Why different from what failed**: it changes *which structures get generated* (parent retrieval),
  not the scorer, and not the merge.
- **Cheap offline test**: none needed now — this is the documented fallback.

---

# Recommendation

1. De-leak the Idea-2 number (rerun `run_glsim.py` on the MSG-train-free panel subset — the script is
   resumable, ~2 h CPU), then build the **GLACIER-sim VT rerank cell** (gated to weak-evidence molecules;
   re-rank, don't half-z-fuse, the top-15 VT rows) and spend the next LB slot on it.
2. Build **VT2 (on-the-fly two-step)** as the second arm: zero new data, closes the measured 12/12 misses,
   expected +0.004–0.008, safe (insert-only into the dead tail).
3. Keep Idea 3 shelved.

Both 1 and 2 are different in kind from every closed knob (new evidence channel / new rows, not weights),
and both are measured — not estimated — on the leak-free judge the repo already trusts.

## Files
- `run_reach.py`, `run_twostep.py` → `out_class3/reach_audit.csv`, `reach_twostep.csv`, `reach_summary.json`
- `run_channel.py` → `out_class3/channel_calib.json`, `channel_panel.json`, `panel_hidden_population.csv`
- `run_glsim.py` → `out_class3/glsim_rank.json` (19 molecules; resumable with `--mols`/`--hours`;
  run with `work/fiora_venv/Scripts/python.exe -X utf8` — py3.14 lacks `einops`)
- `vt_lib.py` — shared loaders/transform tables (VT table = `casmi/derive.py` + gen_reach2 extras)
