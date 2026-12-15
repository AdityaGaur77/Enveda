# AN-PAIR — can a learned pair model pick the right anchors out of the retrieved pool?

## Verdict

**NO-GO.** A LightGBM pair model that predicts Morgan Tanimoto from **spectral-only** pair features can be trained
(held-out Spearman **0.546**) but it does **not** displace the deployed modified-cosine vote: warm the pre-registered
primary `pair` scores **0.26358 vs 0.25908** (Δ **+0.0045**, 95 % CI **−0.0186 … +0.0281**, p(Δ≤0)=0.35), cold
**0.10267 vs 0.09658** (Δ **+0.0061**, CI **−0.0168 … +0.0296**). The best arm anywhere is the 50/50 blend `pairb`
(warm **0.26758**, Δ +0.0085, CI **−0.0064 … +0.0252**; cold **0.11325**, Δ +0.0167, CI **−0.0039 … +0.0400**,
p=0.064) — same shape as the AN-RET cold `mixw` non-result, and not significant in either direction.

The decisive diagnostic is `paird`: restricted to the **same candidates as the control**, the pair model is essentially a
no-op (warm **0.25900 vs 0.25908**; cold 0.10058 vs 0.09658, Δ +0.004, CI −0.006 … +0.017). Everything `pair` gains
comes from *widening the candidate set* (85 % of warm tasks / 90 % of cold tasks pick a different anchor set, Jaccard 0.45 /
0.27), and it pays for that with a **lower** mean Tanimoto of the selected five (−0.006 warm, −0.053 cold, per task) and
much weaker spectra cold (mean cosine 0.680 → 0.528). The model learned "which retrieved neighbour is structurally close"
to ρ≈0.55, but at the deployed weight that information is already carried by modified cosine, and where the two disagree
the model is usually wrong.

A second, independent blocker: the trained model is **4.98 MB** (6.64 MB base64), 6.3× the notebook budget, so shipping
would require retraining inside the notebook (~5.7 min on top of the library it already builds) — affordable, but not
worth paying for a null result. No patched notebook is shipped.

---

## 1. What was measured

Exactly the deployed retrieval, replayed on the 100-molecule `big_depth` bench through the frozen
`analysis/deepseek/analog_bench.py` loader/model/fusion/metrics/bootstrap, with one new pool builder
(`an_pair_pool.py`) and one new arm block (`an_pair_bench.py`):

* **Pool** — the notebook's `load_library` + `build_spectra` + `library_raw_edges` at **τ = 0.15** (superset of the
  deployed τ = 0.6) and `top_m = 100` per adduct, collapsed to one row per (query, structure), truth dropped (raw
  InChIKey-14 **and** canonical tautomer key), top 100 by modified cosine. Warm **8,507 rows / 91 queries** (median 99),
  cold **8,234 / 90** (median 100). The deployed τ ≥ 0.6 subset is flagged `strict`: warm **2,635 / 89** (median 22),
  cold **514 / 68** (median 3.5).
* **Control** `cosd` = top 5 by modified cosine inside `strict`, deployed vote weight `modcos**4`. The replay reproduces
  the deployed anchors with **0 mismatched, 0 missing** of 426 warm / 226 cold rows, and the frozen bench reproduces the
  headline to the last digit.
* **Arms** — each picks 5 anchors; the vote is z-scored over the ±10 ppm tier window and fused as `z_model + λ·z_arm` on
  the fixed grid (0.1, 0.2, 0.3, 0.5, 0.75), exactly as `analog_bench.py` does:

| arm | rule |
|---|---|
| `cosd` (control) | top 5 by `modcos` within the deployed pool |
| `pair` (**primary**) | top 5 by **predicted Tanimoto** over the whole τ = 0.15 pool |
| `paird` | same, restricted to the deployed pool (the control's candidate set) |
| `pairb` | 0.5·z(pred) + 0.5·z(`modcos`) over the whole pool |
| `pairbd` | the same blend within the deployed pool |
| `orc` | top 5 by true Tanimoto to the truth — ceiling only, never a patch |

| scenario | pool rows / queries | strict rows / queries | control `rank_m5_cosd` | reference file |
|---|---|---|---|---|
| warm | 8,507 / 91 | 2,635 / 89 | **0.25908** | `analog_deployed_w4.json` |
| cold | 8,234 / 90 | 514 / 68 | **0.09658** | `an_cold_enveda.json` |

## 2. The pair model

**Labels.** Morgan (radius 2, 2048 bits, stereo-stripped) Tanimoto between the two structures.

**Inputs.** 26 features computed from the two **spectra** and their precursors only (`an_pair_feats.py`) — the same
function runs on library-library training pairs and on query-library inference pairs:

| group | features |
|---|---|
| deployed measures | `modcos`, `ent`, `nl`, `jac`, `matches`, `n_q`, `n_l` |
| match geometry | `frac_q_matched`, `frac_l_matched`, `q_energy_shared`, `l_energy_shared`, `cos_plain`, `cos_bin`, `jac_loose` |
| precursor gap | `dprec`, `abs_dprec`, `rel_dprec`, `shifted` |
| peak placement | `top5_share`, `high_share`, `mass_mean_rel`, `mass_std_rel`, `n_major_q`, `n_major_l` |
| derived | `cos_gap` (`modcos − cos_plain`), `ent_gap` (`ent − modcos`) |

**Training pairs.** 900 library molecules sampled as anchors (InChIKey-14 groups, seed 7), each replayed against the
library itself (`library_raw_edges`, τ = 0.15, top 100) → **82,381 pairs over 887 anchors**; candidates that are the
anchor, its canonical tautomer, or any bench molecule are dropped (26 bench + 11 tautomer + 0 self). Labels:
q10/q50/q90/q99 = 0.107 / 0.182 / 0.429 / 0.794, only **0.95 %** above 0.8 — the retrieved neighbourhood is mostly weakly
related, which is the regime that matters.

**Split.** Group split by anchor: 69,893 train pairs / **12,488 val pairs over 133 unseen anchors**. LightGBM
(`num_leaves 63`, lr 0.05, early stop 80): **841 trees**, fit 2.9 s, val **Spearman 0.546**, MAE 0.077.

**Selection proxy on the val anchors** (what the bench actually asks — pick 5 from ~94). `best of the five` is the top
Tanimoto among the selected five; the pool's best member averages 0.6276, so both selectors leave a lot on the table:

| | top-5 mean Tanimoto | best of the five | pred better / worse (125 anchors) |
|---|---|---|---|
| top 5 by `pred` | **0.4126** | 0.5884 | **52 / 73** |
| top 5 by `modcos` | **0.4217** | 0.5975 | — |

So even on held-out anchors the learned score does not beat modified cosine at *selecting the five* — it predicts
Tanimoto well but is dominated by the same signal `modcos` already encodes. Gain importance is led by `modcos` (2,318),
then `mass_std_rel` (1,061), `n_q` (838), `abs_dprec` (771).

## 3. Warm result

mrr5 over the 100 tasks (`1/(2r)` inside the top 5), paired bootstrap vs `cosd` (4,000 resamples):

| arm | m5 | Δ vs control | 95 % CI | p(Δ≤0) | mean cos | Jaccard | mean TT | headline |
|---|---|---|---|---|---|---|---|---|
| `cosd` (deployed) | **0.25908** | — | — | — | 0.799 | 1.00 | **0.340** | **0.09196** |
| `pairb` | 0.26758 | +0.00850 | −0.0064 … +0.0252 | 0.143 | 0.773 | 0.59 | 0.338 | 0.09498 |
| `pairbd` | 0.26575 | +0.00667 | −0.0111 … +0.0258 | 0.248 | 0.791 | 0.72 | 0.347 | 0.09433 |
| `pair` (**primary**) | 0.26358 | +0.00450 | −0.0186 … +0.0281 | 0.351 | 0.739 | 0.45 | 0.330 | 0.09356 |
| `paird` | 0.25900 | −0.00008 | −0.0207 … +0.0204 | 0.506 | 0.774 | 0.57 | 0.344 | 0.09193 |
| `orc` (ceiling) | 0.35058 | +0.09150 | +0.0615 … +0.1258 | 0.000 | 0.699 | 0.26 | 0.426 | 0.12444 |

Per task, `pair` is better on **9**, worse on **6**, identical on **85** (`pairb` 7 / 4 / 89). `pair` changes the anchor
set on 85 % of tasks but lowers the mean Tanimoto of the five by **0.006** per task; `pairb` leaves it unchanged (+0.002).

The λ sweep shows the effect is small and not monotone in the arm's favour: `pair` reads 0.0743 / 0.1589 / 0.1998 /
0.2387 / 0.2636 where `cosd` reads 0.0662 / 0.1561 / 0.2016 / 0.2352 / 0.2591 — above at four λ, below at λ = 0.3, and
never by more than noise at any λ. `paird` tracks the control within 0.007 mrr5 at every λ and lands 0.0001 below it at
the deployed point, which is the cleanest statement of the result: given the deployed candidate set, the model has
nothing to add.

## 4. Cold result

Same bench, retrieval library with every `enveda-180` row removed (`cold` of `an_cold.md`), same trained model:

| arm | m5 | Δ vs control | 95 % CI | p(Δ≤0) | mean cos | Jaccard | mean TT | headline |
|---|---|---|---|---|---|---|---|---|
| `cosd` (deployed) | **0.09658** | — | — | — | 0.680 | 1.00 | **0.248** | **0.03428** |
| `pairb` | 0.11325 | +0.01667 | −0.0039 … +0.0400 | 0.064 | 0.585 | 0.37 | 0.198 | 0.04020 |
| `pair` (**primary**) | 0.10267 | +0.00608 | −0.0168 … +0.0296 | 0.313 | 0.528 | 0.27 | 0.187 | 0.03644 |
| `paird` | 0.10058 | +0.00400 | −0.0060 … +0.0172 | 0.262 | 0.668 | 0.84 | 0.252 | 0.03570 |
| `pairbd` | 0.09933 | +0.00275 | −0.0075 … +0.0161 | 0.342 | 0.677 | 0.90 | 0.251 | 0.03526 |
| `orc` (ceiling) | 0.19183 | +0.09525 | +0.0647 … +0.1271 | 0.000 | 0.490 | 0.10 | 0.289 | 0.06809 |

`pair` is better on 9 / worse on 7 / identical on 84 (`pairb` 10 / 8 / 82). Cold is the scenario where a wider anchor set
*should* help — the strict pool is only 3.5 candidates wide — and `pair` indeed beats the control at **every** λ
(0.0248/0.0483/0.0706/0.0885/0.1027 vs 0.0235/0.0468/0.0642/0.0813/0.0966). But it buys the extra recall by reaching into
anchors with much weaker spectra: mean cosine of the five falls 0.680 → 0.528 and the mean Tanimoto of the five drops
**0.053 per task** (column means 0.248 → 0.187, the columns covering slightly different task sets).
`paird` — the same pool as the control — lands at 0.10058, i.e. the model's ordering *within* the deployed pool is again
a no-op.

## 5. Why this is not a win

* **The prediction is real but redundant.** Held-out Spearman 0.546, yet on the bench pool its ranking correlates with
  modified cosine at ρ **0.675** (warm) / **0.554** (cold), and it keeps 83 % of its warm top-5 inside the deployed pool.
  A second view of "similar spectrum" cannot separate the truth from the harmful isomer when the spectrum itself does
  not (AN-RET reached the same conclusion with four hand-made measures).
* **All of the apparent gain is pool widening.** `paird` = control. The `pair` improvement only appears once anchors
  below τ = 0.6 are admitted, and it comes with a measurable loss of anchor quality — the exact trade AN-RET's `mixw`
  made cold (there +0.0168, p 0.071; here `pairb` +0.0167, p 0.064).
* **The ceiling is still far away, and the model does not approach it.** The pool's best member averages Tanimoto 0.535
  warm / 0.378 cold; the control's five average 0.340 / 0.248; the oracle beats the control by **+0.0915 / +0.0953 mrr5**.
  Training on 82 k labelled pairs moved mrr5 by +0.0045 / +0.0061, i.e. 5–6 % of the headroom.
* **The signal is not in the spectra the deployed matcher sees.** Predicting Tanimoto from a *pair of cleaned consensus
  spectra* hits ρ≈0.55; the oracle needs ρ high enough to reorder the top 5, which is a much harder ask and is not
  reached by more features or a stronger regressor on the same inputs.

## 6. Cost

All timings on the 16-core Windows laptop; the Kaggle multiplier is the ×1.5–×2 per-core penalty measured in
`an_time.md`.

* Pair features: **0.58 ms per candidate** warm, **0.54 ms** cold → ~54 / 50 ms per query (median 99 candidates).
* Model inference: **0.0061 ms per pair** (52 ms for the full 8,507-row warm pool) — negligible; a shipped version would
  add ~60 ms per query to the retrieval path, i.e. ~90–120 ms on Kaggle.
* Pool build, one-off: warm **236 s** (of which the library build is 167 s), cold **97 s** (31 s library).
* Training, one-off: **754 s** single process (library 166 s, edge replay 293 s, features 45 s, fit 3 s) for 900 anchors.
* Bench, 100 tasks @ 4 workers: warm **118 s**, cold **117 s**.

## 7. Shipping constraint

The trained booster is **4,980,470 bytes** (6,640,626 as base64), i.e. **6.3×** the 1,048,576-byte notebook budget, so it
cannot be embedded. In-notebook retraining would fit the ~10 min allowance (~5.7 min of edge replay + features + fit on
top of the library the notebook already builds), but that is only worth doing for a result that clears the gate.

## 8. Leak-free statement

* No bench molecule enters training: the 100 query structures, their `sanpier` keys and their canonical tautomer
  InChIKey-14 are excluded as anchors **and** as candidates (200 keys; 26 candidate rows actually dropped).
* The query's own structure is removed from the bench pool raw and under the canonical tautomer/stereo re-key, the rule
  `analog_deployed.py` uses; warm drops 91 truth rows, cold relies on the library (`train_no_enveda.parquet`) plus one
  incidental collision.
* The model never sees a query structure — CASMI provides none; it consumes two spectra and two precursors, which the
  deployed pipeline already has. Labels use structures of **library** molecules only.
* Validation is a group split on the anchor, so no anchor's pairs appear on both sides.
* Nothing is fit on the 100 benchmark molecules: λ grid, blend weights and vote weights are fixed constants written
  before the run, and the control reproduces 0.25908 / 0.09658 exactly.
* `orc` is the only truth-dependent arm and is a ceiling diagnostic. No web, no Kaggle, no submission, no push;
  everything new is under `analysis/deepseek/`.

## 9. Reproduction

```bat
:: 1. train the pair model (900 anchors, group split, bench molecules excluded)
py -3.14 -X utf8 analysis\deepseek\an_pair_train.py --anchors 900 --out an_pair_train.json

:: 2. bench pools with the full pair feature block (τ = 0.15 superset, τ = 0.6 subset flagged `strict`)
py -3.14 -X utf8 analysis\deepseek\an_pair_pool.py --train data\train.parquet ^
   --out an_pair_pool_warm.parquet --nb analog_deployed_neighbors.parquet
py -3.14 -X utf8 analysis\deepseek\an_pair_pool.py ^
   --train analysis\deepseek\work\an_cold\train_no_enveda.parquet ^
   --out an_pair_pool_cold.parquet --nb an_cold_enveda_neighbors.parquet

:: 3. frozen bench (100 tasks, 4 workers)
py -3.14 -X utf8 analysis\deepseek\an_pair_bench.py ^
   --cand an_pair_pool_warm.parquet --scenario warm --out an_pair_warm.json --workers 4
py -3.14 -X utf8 analysis\deepseek\an_pair_bench.py ^
   --cand an_pair_pool_cold.parquet --scenario cold --out an_pair_cold.json --workers 4

:: 4. tables / diagnostics
py -3.14 -X utf8 analysis\deepseek\an_pair_report.py
py -3.14 -X utf8 analysis\deepseek\an_pair_diag.py
py -3.14 -X utf8 analysis\deepseek\an_pair_poolstats.py
```

Outputs: `work/an_pair_train.json`, `work/an_pair_model.txt`, `work/an_pair_pool_warm.parquet`,
`work/an_pair_pool_cold.parquet`, `work/an_pair_warm.json`, `work/an_pair_cold.json`.

## 10. Files

* `analysis/deepseek/an_pair_feats.py` — the 26 pair features (`pair_features`, `finalize`, `to_vector`), with the
  deployed `modified_cosine` precursor-shift convention and a self-test (`an_pair_selftest.py`).
* `analysis/deepseek/an_pair_train.py` — library-library pair build, Tanimoto labels, group split, LightGBM fit,
  held-out selection proxy.
* `analysis/deepseek/an_pair_pool.py` — bench pool with the pair features, control check against the deployed neighbours.
* `analysis/deepseek/an_pair_bench.py` — the six arms, frozen bench scoring, paired bootstrap, oracle ceiling.
* `analysis/deepseek/an_pair_report.py`, `an_pair_diag.py`, `an_pair_poolstats.py`, `an_pair_selftest.py`,
  `an_pair_nums.py` — tables, per-task win/loss, pred-vs-cosine diagnostic, feature self-test, cost.
* This file. No other path changed; nothing committed or pushed.

**Bottom line:** spectral-only pair features predict structural similarity (ρ 0.55) but do not rank the retrieved pool
better than modified cosine at the deployed weight — within the deployed pool the model is a measured no-op. The +0.005
warm / +0.006 cold comes from admitting weaker anchors, costs anchor quality, and its CI straddles 0. The deployed
`cosd` ordering stays; the remaining gap to the oracle (+0.09) is not recoverable from the cleaned spectra the matcher
already sees.
