# IDEAS2 — glm

**Verdict: the best testable idea (cross-CE lability axis) is DEAD at three instruments; the only 3-molecule-upside lever (arms-grid solve) is dead on data availability; four more ideas below with cheap tests.**

## Defaults rejected

1. **Another rank-1 swap/gate or fusion lambda.** Closed; public arms making the same change land at −0.004…+0.004 (`an_gold` §4); "swap everywhere" measures −0.047 — every wrong fire pays for its win.
2. **Wider pool / bigger generator for the absent 40–45%.** `an_gen/pool/origin/xadd` closed; an_gen's oracle is +0.0022.
3. **More neural scorers / GLACIER fine-tunes.** Closed (seeds, ft2/ft3, bgunshui −0.010); GLACIER/ICEBERG memorised on 202/234 judge molecules.

Seed: "steal" → answers from measurements already paid for (217 public scores; 268 unfused columns); "a team that does not get along" → engine-1 (0.7605) outvoted by its committee (0.6210); "laundromat/fatigue" → the washed-out CE axis.

## The 6 ideas

| # | idea (kind) | mechanism | board transfer → cheapest falsification on repo files | effort |
|---|---|---|---|---|
| 1 | **Cross-CE lability channel** (across-acquisition dynamics; big_isomer tested aggregation, not trajectories) | Board spectra have CE 20/40/60 rows (341/400 molecules) the scorer collapses to one scalar; lability profiles could separate same-formula isomers. | Only hidden-test columns; board multi-CE structure matches train → **RAN, below.** | done, ~3 h |
| 2 | **Arms-grid inverse solve** (public-LB inverse inference; board-direct) | 78-arms holds 217 public scores of known single-knob changes; recompute per-molecule deltas, solve NNLS, swap where many arms agree. | Measures the board itself; 3–5 confirmed flips = the gold gap → **RAN (feasibility):** artifact is score-level; per-molecule deltas need hidden spectra → NO-GO. User-side variant = new probe submissions (rules-gray). | done, 0.5 h |
| 3 | **Tautomer-variant rescoring** (score-side, not set-side) | The metric canonicalises tautomers but the scorer sees one form; score = max over a candidate's tautomers under the frozen scorer. | Tautomer forms are arbitrary on the board; no training → rescore the 75 pairs' variants (r1bench CPU scorer); flipped pairs, both halves. | ~4 h |
| 4 | **Unfused-channel pair sweep** (diagnosis of the 268 deployed columns) | A live channel (frag2/derivation/el/xs) may separate truth-vs-impostor pairs but lack a fusion slot. | A column clearing ≥0.62 on both md5 halves is a new fusion feature → eng1_rows groupby, per-column pair accuracy. | ~1–2 h |
| 5 | **Scaffold-parent + spectral-scorer generation** (absent bucket, new ranking) | an_gen parented from anchors, ranked by the analog vote; instead parent from the query's own subformula evidence, rank products with the frozen scorer. | Generation and scoring are board-identical → on an_gen's warm products: does the frozen scorer rank the true product above siblings? | ~5 h |
| 6 | **Isomer pair-head on the frozen encoder** (training instrument, retargeted) | Freeze the deployed encoder; train a head on train-parquet same-formula pairs (symmetric difference features). | bench_npc sits outside the training fold — real generalisation → evaluate on its 297 rank-1 errors; GO if accuracy ≥0.60, CI clear of 0.5. | ~6 h |

## Test result (idea 1)

Train timsTOF `[M+H]+`: 97,175 molecules with CE20+40+60 rows → 4,848 isomer pairs (Tanimoto ≥ 0.6), 1,500 used + 400 controls.

- **v1 (preregistered):** true molecule picked by matching a CE40/60 query against own vs rival's CE20 reference: **acc 0.199 / 0.228**; ambiguous stratum (same-CE cosine ≥ 0.80, n=734): **0.334 [0.300, 0.369]**. FLIP sanity 0.48 ✓. RANDOM-F control 0.005 → confounded: **other molecules' same-CE spectra rival a molecule's own cross-CE similarity** (0.375 vs 0.370).
- **v2 (IDF repair):** unchanged (ambiguous n=1,015: 0.313 [0.286, 0.342]) — background smears across ±0.02 Da; structural confound.
- **v3 (lability profiles, no matching):** pairs' CE20→CE60 direction agreement on strongly-changing shared bins: **median 1.000, q1 0.909, 553 pairs** — the CE response is backbone-determined.

**Verdict: NO-GO.** CE adds more spectral variance than molecule identity at fixed CE, shared by congeneric isomers; the `ce = mean` collapse loses nothing isomer-relevant. Warning for the running CE work: CE-conditional intensity rules separate backbones, not isomers.

## Bottom line

At the ~2 % offline→board transfer, ideas 1/3/4/5/6 cannot deliver 3+ rank-1 flips; idea 2 could, and needs hidden spectra (or user-made probes). Code: `analysis/deepseek/ideas2/glm/`. No edits to `kaggle/`/`HANDOFF.md`; no pushes or submits.
