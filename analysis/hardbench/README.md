# Hard isomer bench (2026-11-07)

A clean, natural-product-heavy test set with pipeline-like rival lists, built to measure rank 1-3 isomer separation.
Everything here runs locally. Nothing was pushed to Kaggle.

## Files
| path | what |
|---|---|
| `build_bench.py` | builds the bench in 5 cached stages: select, structures, neural, rr8, assemble (~35 min with 14 processes) |
| `eval_baseline.py` | baselines -> `work/hardbench/baseline_report.json`, `baseline_ranks.parquet` |
| `train_rank.py` | STEP 2 LightGBM lambdarank, scaffold CV and library CV -> `step2_report.json`, `step2_oof.parquet` |
| `ablate.py` | feature-subset checks for leaks and shortcuts -> `ablation_report.json` |
| `vendor/` | sources taken verbatim from the 0.482 notebook (romanrozen): `frag_rescore.py` (`_physical`), `rr_features.py` (`_RR8_FEATURES`), `rr_overlay.py`, `rr8_model.txt` (`_RR8_MODEL_Z`; its sha256 matches the notebook's check) |

Outputs are in `work/hardbench/`:
- `bench_hard.parquet`: one row per (molecule, candidate). Holds `is_truth`, the neural scores `nn`/`nn_cos`/`nn_fp`, `pop`, `eng`/`eng_rank`, the 49 RR8 features averaged over spectra, `frag_def`/`frag_base`, `rr8`, `formula_lead`, `formula_share`, `mass_ppm`, `tani_leader`, `src`, and the diagnostic columns `formula_match_DIAG` and `tani_truth_DIAG`.
- `bench_hard_spec.parquet`: one row per (molecule, candidate, spectrum). Holds the RR8 features plus the neural score for that spectrum, with adduct, mode, CE, instrument and library.
- `bench_hard_mols.parquet`: one row per molecule. Holds the stratum, Murcko scaffold, `ingest_lib`, window size and `truth_win_rank`.
- `bench_hard_spectra.parquet`: the peaks used.

## How the bench is built
- **Molecules.** Only keys in the sanpier holdout (`split == 'validation'`). The sanpier key is recomputed with the kit's own `structure()`; the one molecule whose key is in the train split was dropped.
  - Stratum **np** (2,342 molecules): COCONUT-2026 or LOTUS keys. They come from gnps, pluskal, spectraverse, riken, massbank and mona, measured mostly on Orbitrap and QTOF.
  - **timsTOF NPs do not exist here.** The enveda-180 holdout (18,178 structures) contains 2 natural products.
  - Stratum **tims** (590 molecules): random enveda-180 holdout molecules that are not natural products, kept for an instrument check.
- **Spectra.** Up to 48 per molecule, picked round-robin over adduct x CE groups, using the 10 test adducts.
- **Window.** Neutral mass = median of v4b `chem.neutral_mass` over the molecule's spectra. All pool structures (710,701) within ±10 ppm are taken. Molecules whose truth falls outside the window were dropped (164).
- **Cap.** Candidates are ordered by z(nn over the window) + 0.15·pop, the frozen v19 re-rank with the sanpier score standing in for the v4b ranker. The top 60 are kept, and the truth is always added. The proxy order itself would keep the truth in 96.4% of np molecules.
- **SMILES.** Taken from the pool for every candidate, the truth included.
- **Neural score.** Only `best_validation_model.pt` is used.

## Baseline (np, n=2,342; median list 47.5; 43% of windows have >60 structures)
| score | MRR@25 [95% CI] | top-1 |
|---|---|---|
| z(nn)+0.5 z(pop) | 0.535 [0.518, 0.551] | 0.394 |
| nn alone | 0.420 | 0.287 |
| MetFrag-lite (`frag_def`) | 0.531 | 0.402 |
| RR8 score alone | 0.548 | 0.416 |
| RR8 deployed rule on the nn_pop order | 0.596 [0.580, 0.612] | 0.462 |

The truth's best rival has the same formula 81% of the time, with median Tanimoto 0.23 to the truth.

## Leaks found and closed
- `formula_match` compared each candidate with the truth's formula, which made it 1 for every truth. It was the #4 feature by gain.
  - It is renamed `formula_match_DIAG` and never used as a feature.
  - It is replaced by `formula_lead` (same formula as the window leader) and `formula_share`.
- `src` and the `_DIAG` columns are never features.
- `rr8` is not a model input. It may have been trained on these molecules, which would make it optimistic.
- Popularity shortcut: truths are library compounds, while 72% of rivals are COCONUT-only. Two checks for this:
  - "src-matched" lists, where rivals are restricted to train-set structures like the truth.
  - A model trained without pop, then given the same fixed 0.5 z(pop) as the baseline.

## STEP 2 results (np stratum, out-of-fold)
| model | lists | MRR | vs z(nn)+0.5z(pop): ΔMRR [CI] | vs RR8 rule |
|---|---|---|---|---|
| full features (incl. pop), scaffold CV | full | 0.700 | +0.165 [0.151, 0.179] | +0.104 [0.092, 0.117] |
| full features, library CV | full | 0.685 | +0.150 [0.136, 0.165] | +0.089 |
| full features, scaffold CV | src-matched | 0.774 | +0.121 [0.107, 0.134] | +0.066 |
| no pop (spectrum + nn) model + 0.5 z(pop) | full | 0.666 | +0.132 [0.118, 0.146] | +0.070 (MRR) |
| no pop model + 0.5 z(pop) | src-matched | 0.756 | +0.102 [0.089, 0.116] | +0.048 (MRR) |
| fragment features only + 0.5 z(pop) | full | 0.646 | +0.111 [0.096, 0.127] | +0.050 (MRR) |
| structure facts + pop only (no spectrum) | full | 0.403 | -0.132 | n/a |

Per-fold deltas for the full model vs the baseline:
- Scaffold folds: +0.119, +0.145, +0.225, +0.172, +0.171. Every CI excludes 0.
- Library folds: gnps +0.147, massbank +0.085, mona +0.122, other +0.217, pluskal +0.152, riken +0.170. msdial (n=27) +0.040, CI includes 0.

tims stratum (enveda-180, timsTOF, scored by the scaffold-fold models): 0.834 vs baseline 0.530, and vs the RR8 rule +0.122.

**Caveats.**
- The baseline has no GLACIER or ICEBERG term. The real pipeline does, and that term overlaps with fragment evidence.
- The np spectra are library spectra (Orbitrap/QTOF), not the hidden test's timsTOF.

## Production-like re-test (2026-11-07): nn_ens = 0.5 z(sanpier) + 0.5 z(control)
`score_control.py` adds `nn_ctrl*` from the control model (work/synth_results/A/out_scontrol; corr with sanpier 0.92).
Baseline z(nn_ens)+0.5 z(pop) MRR 0.578 / top-1 0.439; RR8 rule on that order 0.634 / 0.503 (np, n=2,342).

| model (out-of-fold, np) | MRR | vs baseline | vs RR8 rule |
|---|---|---|---|
| stand-alone order, all features incl. pop (scaffold / library CV) | 0.718 / 0.711 | +0.140 / +0.133 | +0.085 [0.072, 0.097] / +0.077 |
| stand-alone no-pop model + 0.5 z(pop) (scaffold / library) | 0.692 / 0.683 | +0.113 [0.101, 0.125] / +0.104 | +0.058 / +0.049 |
| **swap through the RR8 rail**, overlay-visible features only (`deploy_eval.py`), alpha 1 | 0.637 (scaf) / 0.640 (lib) | +0.058 | +0.003 [-0.003, 0.009] / +0.006 [0.000, 0.013] |
| swap through the rail, + both neural scores (no pop), alpha 1 / alpha 2 | 0.636 / 0.655 | | +0.002 / +0.021 |

The stand-alone gain disappears through the deployed rail (leader-formula group, z(-log position) + alpha z(score)).
GLACIER is not in this baseline: CPU scoring needs ~800k (candidate, [M+H]+ spectrum) jobs at 4-12 jobs/s
(work/r1bench GLACIER logs) = 18-55 h; one spectrum per molecule = 106k jobs = 2.5-8 h. Not run.
