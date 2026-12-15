IDEA

Only the swap has a measured positive (+0.004); every neighbour below is untested.

## Defaults rejected
1. **`TOP_NEIGHBOURS` 16/24.** 12→16 scored 0.527 on the 0.527 code, +0.000. Checks: 8→12 was +0.001 on three bases (0.520→0.521, 0.522→0.523, 0.524→0.525), so the curve is flat; the insert is union-guarded, so extra neighbours cannot drop a candidate; two notebooks report the tie.
2. **Re-tilt fusion weights.** v23 moved 0.10 from ICE/GL to the four scorers: 0.527, +0.000. Checks: H1N1 = AS355, 0.526, +0.000; rank 1 is locked, so weights only reorder 2-25; 42 of 79 historical arms fell.
3. **Unlock/double-lock rank 1.** KEEP1 on STRAT: 0.523, −0.001 (C71); lock extended to ranks 1-2: 0.522, +0.000 (C65). Checks: the +0.004 swap already re-opens rank 1 on 4/4 agreement; Pair23 after the lock: +0.000 (C66); guards on guards never added.

## Measured arms on p524 → 0.531
| notebook | knob/change | value | public LB | base LB |
|---|---|---|---|---|
| jiyuhao1213 | GLACIER policy | H1N1 → AS355 | 0.522 | 0.522 |
| panyizhou / omerfaruk | fuse75 bundle / STRAT rollback | 0.75/0.75 / on | 0.523 / 0.524 | 0.522 |
| jnliang e160 | 6-model fusion + KEEP1 + STRAT | 6 scorers | 0.526 | 0.524 |
| kozykappa / dennis6886 | `TOP_NEIGHBOURS` | 8 → 12 | 0.527 | 0.526 |
| banany v22 | `TOP_NEIGHBOURS` | 12 → 16 | 0.527 | 0.527 |
| banany v23 | positive-mode weights | ICE/GL −.10 | 0.527 | 0.527 |
| sanpier | rank-1 swap: 4/4, cap 15, guard .825, ICE-blind | on | 0.531 | 0.527 |
| C72 / kozykappa | AN2 top share | 0.5 → 1.0 | 0.523 | 0.524 |
| C65 | KEEP1 on ranks 1-2 | on | 0.522 | 0.522 |
| C66 | Pair23 after KEEP1 | on | 0.522 | 0.522 |

79-arm ledger: 5 > +0.002, max +0.006, 42 fell, none on 0.512+.

## Untested neighbours, ranked
1. **`C2_CAP` 15→25.** The only measured positive mechanism (+0.004); fires the next largest-margin ICE-blind lists. Each rank-2→1 is ~0.004 public, so marginal gain is positive but smaller.
2. **Arm b: ICE-covered, 4/4 + fused margin > 0.** Authored in the cell, never scored; covered leaders are right more often, so expect less than arm a.
3. **3-of-4 agreement.** Loosens the only positive rule; no board evidence.
4. **`C2_LIB_GUARD` 0.825→0.90.** Adds medium-library lists; no measured sign.
5. **Challenger depth 25→10.** Fewer, higher-precision fires; cannot exceed cap-15.
6. **`MAX_QUERY_SPECTRA` 6→10** (v15, pending): upstream supply; neighbour knob saturated.
7. **KEEP1 off on nonweak lists only.** C71 measured −0.001 at 0.524; a stratum split is untested.
8. **Drop V11 (0.08).** v23 already tied.
9. **AS355 on 0.531; `TOP_NEIGHBOURS` 24.** +0.000 at the nearest value.

## Control
Rows are proposals, not claims; no offline result is reported. Any offline arm must beat a random-jitter control on the same lambda grid, ≥100 draws, fit-selected: jitter alone gains ~+0.003.
