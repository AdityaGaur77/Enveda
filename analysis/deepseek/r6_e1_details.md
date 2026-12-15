# R6-E1 details (companion to r6_e1.md — full tables)

All numbers: dMRR per molecule, paired bootstrap 95% CI (10k, rng 0), md5 halves (fit selects, test reports),
fit-selected grids; per-spectrum sanpier scores with exact score_neural.py math; pairs = baseline top-2
(truth vs closest same-formula rival). Grouping via cell_39 `_condition`/`adjudicate` source, byte-identical.

## Benches
| bench | mols (>=2 groups) | instrument / class | adjudicator checkpoint | leak |
|---|---|---|---|---|
| bench_mix | 2,974 / 3,000 | timsTOF / non-NP | best_validation (holdout) | clean |
| bench_npc | 277 / 1,016 | gnps/riken/mona / NP | best_validation (holdout) | clean |
| panel | 201 / 227 scored | timsTOF / NP (enveda-np-examples) | best_validation vs final_model | 232/250 identities in final's train; 18 clean (17 scored) |
| cross pairFinal_voteBV | 201 | timsTOF NP | pair = final mean, votes = bv | board analogue (leaked pair-maker) |
| cross pairBV_voteFinal | 201 | timsTOF NP | pair = bv mean, votes = final | clean pair-maker, deployed adjudicator |

## Arms (dMRR, [CI], fired, fix/break, precision, fires/400)
| arm | bench_mix | bench_npc | panel_bv | panel_final | cross Final→BV | cross BV→Final |
|---|---|---|---|---|---|---|
| E1 deployed | −0.032 [−0.040,−0.024] f863 190/379 p.220 | −0.096 [−0.125,−0.067] f110 12/65 p.109 | +0.005 [0.000,+0.012] f8 2/0 p.250 | +0.005 [0.000,+0.012] f12 2/0 p.167 | +0.002 [−0.005,+0.012] f36 2/1 p.056 | +0.010 [0.000,+0.022] f45 5/1 p.111 |
| mean | −0.037 | −0.110 | 0 fires | 0 fires | −0.007 | +0.007 |
| single-group | −0.032 | −0.096 | +0.005 | +0.005 | +0.002 | +0.010 |
| strict mg3 f1.0 | −0.016 | −0.042 | 0 | 0 | +0.002 | 0.000 |
| n_weighted | −0.037 | −0.108 | 0 | 0 | −0.007 | +0.007 |
| loose mg2 f0.5 | −0.046 | −0.123 | +0.005 | +0.002 | −0.007 | 0.000 |
| gate+mean | −0.031 | −0.092 | 0 | 0 | +0.002 | +0.007 |
| best tau (fit) | −0.016 (tau .4) | −0.061 (tau .4) | +0.005 (tau 0) | +0.005 (tau 0) | +0.002 (tau 0) | +0.010 (tau 0) |
| uncertainty margin<q25 | +0.001 (fit −0.0005) | +0.002 (test 0) | 0 | +0.002 (test 0) | 0.000 (fit +/test −) | 0.000 (fit +/test 0) |
| jitter twin of deployed (test half) | −0.029 | −0.109 | +0.002 | +0.003 | n/a | n/a |

fires/400 (deployed): 116 / 159 / 16 / 24 / 72 / 90. net flips/400: −25 / −76 / +4 / +4 / +2 / +8.
Jitter controls (fit-σ, arm test vs twin test): bench_mix −0.015 vs −0.029 ✓; bench_npc −0.056 vs −0.109 ✓;
panel_bv +0.005 vs +0.002 ✓; panel_final +0.0025 vs +0.0032 ✗ (fails).

## Baseline pair profiles and vote quality
| bench | P(truth@1) | P(truth@2) | P(vote B | truth@2) | P(vote B | truth@1) | odds ratio |
|---|---|---|---|---|---|
| bench_mix | .540 | .173 | .440 | .301 | 1.46 |
| bench_npc | .507 | .125 | .376 | .527 | 0.71 |
| panel_bv | .110 | .100 | .356 | .223 | 1.60 |
| panel_final | .109 | .074 | .371 | .315 | 1.18 |
| cross Final→BV | .109 | .074 | .274 | .241 | 1.14 |
| cross BV→Final | .110 | .100 | .404 | .330 | 1.22 |

Break-even for the swap needs odds ratio > P(t1)/P(t2) ≈ 3–5 (board). tau family (bench_mix): tau 0→0.4 =
−0.032→−0.016 monotone toward "never fire"; margin family similar. Deployed = single-group on ≥2-group molecules
(min_groups only bites at 1 spectrum, which the board gate excludes); n_weighted = mean (singleton groups).

## Board pricing (public ≈125/400; 1 net flip = +0.004; ΔLB = net/400 × 0.00125)
Board pair rates assumed P(t1) .45–.55, P(t2) .07–.13. bench_mix rates (sens .369, ffr .236) → ΔLB −0.029…−0.052;
bench_npc (sens .343, ffr .458) → −0.053…−0.114; panel_final (sens .133, ffr 0/22, CI [0,.14]) → −0.030…+0.009;
cross BV→Final (sens .250, ffr .045) → −0.006…+0.013. Point ≈ −0.005, ±2 flips/400.

## Facts used
- test.parquet: 400 molecules, 1,213 spectra; every (polarity, adduct, CE-bin) group is a single spectrum
  (singleton_check.py); groups/mol 1–9, mean 3.03; 345/400 ≥2 groups; CE bins (20),(40),(60),(20,40,60).
- sanpier v1 manifest: 273,833 identities (246,450 train / 27,383 validation); panel 250/250 in manifest,
  232 train / 18 validation (leak_table.py). Deployed E1 reads final_model.pt (cell_07 line 126).
- Panel candidates: structure_in_pool_no_reference, same-formula, structure-resolved; truth always resolved.
- p531e1 queue: E1 as cell 40, before p531's own 4/4 neural rank-1 swap (cell 41) — unmodelled interaction.
