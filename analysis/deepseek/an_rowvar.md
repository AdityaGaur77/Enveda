NO-GO
# AN_ROWVAR — row-variance sign flip (R1n/R1m)

## Defaults rejected
1. Row-std as another z-channel in the fusion — the an_gate/an_cols graveyard holds 34 such arms, none positive; the task prescribes changing aggregation inside the neural channel instead.
2. Max-pooling rows (best-CE-row score) — discards the consensus the mean carries; kin to the dead consensus-spectrum path.
3. Normalized spread (std/mean or z-scored std) — a fitted normalizer on 322 fit molecules is fit-half noise; the prescribed forms are parameter-free given λ. λ grid (0.25, 0.5, 1, 2, 4), fixed before any test-half run, topped at 4 because R1's pick sat on its old 1.0 boundary.

## Kill test (bench_npc, 655 nn+ftA; md5 fit/test 322/333; tie-avg MRR@25; 10k bootstrap; rank-1 W/L)
Anchor: R1 rerun reproduces fit +0.0065 / test −0.0083 [−0.0175, −0.0006], 1W/5L — PASS.

| arm | fit dMRR | test dMRR [CI95] | W-L |
|---|---|---|---|
| R1n mean+λ·std, λ*=2 | +0.0022 | −0.0018 [−0.0149, +0.0119] | 9W/9L |
| R1m mean+λ·(max−mean), λ*=0.25 | +0.0007 | +0.0010 [−0.0049, +0.0073] | 2W/2L |
| D0 rank by row-std (diagnostic) | −0.0605 | −0.0658 [−0.0979, −0.0343] | 20W/45L |

Both arms cross zero → NO-GO. R1's significant negative does not survive its own sign flip: promoting spread does nothing — fit-half luck, not truth enrichment. Fit-half dMRR across λ is non-monotone noise (±0.005), the size of the picks.

## Rows control (test half)
n_rows is constant within a molecule and dMRR is paired per molecule, so row count cannot bias the metric; strata locate effects. R1n: rows=2 −0.027 (n 36), rows=3 +0.010 (n 39), rows≥4 −0.0001 (n 200). Std grows with row count (median mean-std 0.32 / 0.40 / 0.56), but the highest-std stratum shows the smallest effect — no "more rows = higher std" artifact. Same- vs mixed-adduct rows (145/552 multi-row molecules): R1n −0.0008 vs −0.0067, R1m −0.0007 vs +0.0072 — signs flip; noise. Within molecules, corr(mean, std) is mildly negative (median −0.17): spread is not a shadow of the mean.

## Channel and plug-in
Std is over the per-row neural channel sc_i = cos_i/T + 2·fp_i (T=0.1, fpw=2; rows = the molecule's query spectra — CE ladders, sometimes mixed adducts). v69-fair cannot judge this: work/out_v69-fair{0,1,2}/rank_rows.parquet holds one fused_score per candidate, no per-row scores. In p524 (analysis/outside/p524_decoded/cell_07.py, neural_scores.py) it would replace `neural_score = combined.mean(0)` with `combined.mean(0) + λ·combined.std(0)`; `neural_std = combined.std(0)` is already dumped per candidate.

Code: analysis/deepseek/an_rowvar/kill_rowvar.py.
