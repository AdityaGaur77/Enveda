# AN-HEDGE + AN_FULL (pick5): stack audit

Scope: the two analogue add-ons in `analysis/deepseek/` (`an_hedge_cell.py`, `an_pick5_cell.py`),
measured alone and stacked on one common bench. Nothing here is a Kaggle run, a submission or a
network call; every number below is reproducible from the scripts listed at the end.

## Verdict

**Do not stack them, and do not ship pick5.**

| claim | status | why |
|---|---|---|
| hedge = +0.0040 on the analogue-merged list | **CONFIRMED**, robust | +0.00399 test / +0.00434 full, 0 losses, identical under 3 bootstrap seeds and an alternate split; 1.8 ms/task; fail-closed |
| pick5 = +0.0265 warm | **NOT CONFIRMED as a deployable gain** | the entire gain comes from tier rows carrying the truth's own InChIKey-14; on the real final-25 lists it is +0.0008, CI crosses 0; 1.5 s/task, not 3 ms |
| stack beats each alone | **NO** | hedge +0.00434 vs ship; stack 0.69607 vs hedge 0.69634 (pick5 *subtracts* 0.0003, i.e. noise). The two are not additive |
| the analogue chain helps the submitted list | **NO on the measured base** | base (v66-SIM final-25) 0.75344 → ship 0.69200 (−0.06062, 1W/127L); hedge recovers +0.004 of that, stack still −0.057 |

Bottom line: keep the hedge only if the analogue overlay itself is kept; it is a real but tiny
+0.004 on top of a chain that is −0.06 against the unmodified base. Drop pick5: its headline is
tier coverage of the truth, not the fused selector, and it costs 8.6% of the notebook budget.

## Defaults rejected

Written before the design; none is used because the project facts contradict it.

1. **Re-run the notebooks and check that the printed headline reproduces.** Reproducing a number
   on its own bench proves determinism, not independence. Used new bootstrap seeds, an alternate
   split salt, and a second bench (307 real final-25 lists) instead.
2. **Measure each add-on on its own bench and add the deltas.** The two headlines sit on different
   bases (hedge on merged 25-lists, pick5 on the model's raw 25-list), so the deltas are not
   additive. Built one common bench with a single base and four arms (`shipped`, `pick5`, `hedge`,
   `stack`).
3. **Accept "truth key excluded" from the code comments.** The `an_full` docstring says the truth
   key is excluded, but the ±10 ppm window does not filter it. Measured the own-key share instead
   of trusting the comment.

## The two benches

| bench | base | n | why it exists |
|---|---|---|---|
| common SIM | v66-SIM final-25 lists (`work/out_v66-sim{0,1,2}/rank_rows.parquet`), real submissions, 5 inserted keys each | 307 of 310 (3 empty windows) | one base, all four arms; the only place "stack vs alone" is a controlled comparison |
| an_full | the sanpier model's own top-25, no insertion | 100 warm / 100 cold | the add-ons' own bench, where pick5's headline lives |

Common-bench integrity: `shipped` reproduces **0.69200** exactly, and its truth rank matches the
`an_hedge_b_warm` dump on **307/307** rows (0 mismatches), so the hedge numbers and the SIM
numbers are on the same lists.

### Common SIM bench, MRR@25

| arm | MRR@25 | Δ vs `shipped` [95%] | W/L/T vs `shipped` |
|---|---|---|---|
| base (real final-25) | 0.75344 | — | — |
| `shipped` (amax top-5) | 0.69200 | — | — |
| `pick5` (z(model)+z(amax)) | 0.69281 | +0.00081 [−0.00109, +0.00326], p≤0 0.282 | 1 / 2 / 304 |
| `hedge` | 0.69634 | +0.00434 [+0.00163, +0.00760], p≤0 0.000 | 8 / 0 / 299 |
| `stack` (pick5 + hedge) | 0.69607 | +0.00407 [+0.00109, +0.00760], p≤0 0.006 | 8 / 1 / 298 |

`shipped` vs base: −0.06062 [−0.06938, −0.05178], **1 win / 127 losses**. The merge mostly
displaces answers the base already had. Hedge alone vs base: −0.05710; stack vs base: −0.05737.

### an_full bench (pick5's own)

| arm | warm MRR@25 | cold MRR@25 |
|---|---|---|
| `rank_model` (no insertion) | 0.03016 | 0.03016 |
| `shipped_cos4` | 0.22832 | 0.08215 |
| `ins_full1` (pick5 headline) | 0.25482 | 0.09174 |
| `ins_1_pool25` (deployed variant) | 0.25132 | 0.09090 |

Warm headline +0.0265 [+0.00542, +0.04892] (new seed; author seed +0.0265 [+0.00575, +0.04859]),
pool-25 +0.0230 [+0.00041, +0.04634]. Cold +0.00958 [−0.00417, +0.02642], not significant.

## Leak check: where the pick5 gain actually comes from

No truth-derived gate in either cell: neither reads a label, a rank or an `is_truth` column; pick5
scores `feat.structure(smiles)` of the tier rows only. The leak question is list membership.

The `an_full` window is PubChem ±10 ppm around the query's neutral mass. It does **not** filter
the query's own InChIKey-14, so its rows include the truth whenever the compound is an exact tier
hit. That is a legitimate candidate, not a label leak — but it decides the headline:

| warm rows | n | shipped MRR | pick5 MRR |
|---|---|---|---|
| truth already in the model 25-list | 10 | 0.25321 | 0.25321 (identical) |
| truth outside the model 25-list | 90 | 55 rows, 0.22556 | 57 rows, 0.25500 (54 shared, 3 new) |

On the 10 in-base rows the merge is identical for both arms and *lower* than the untouched list
(0.30157 → 0.25321): insertion pushes down truths the model already had.

Only a tier row carrying the truth's own ik14 can put it back on those 90 rows (no other key maps
to that identity). So if the insertion-only rows are dropped, `ins_full1 − shipped_cos4 = 0.00000`
by construction: **the whole +0.0265 is the tier containing the compound, and the shipped amax-only
cell already gets 54 of the 57 recoveries.** Pick5's own contribution is 3 rows over a 100-row
bench. On the common bench that contribution is +0.0008, CI through zero.

Corollary for the report's claim: the an_full `rank_model` base is 0.03016, versus 0.75344 for the
v66-SIM base. The +0.0265 was measured on a base ~25× weaker than the deployed list, where
insertion has room to help; on the deployed list the same merge is negative.

Hedge cannot leak by construction: `_hedge_swap` only reorders the merged 25 SMILES, so membership
is unchanged, absent-truth rows score Δ=0, and it can neither add nor remove a candidate.

## Fail-closed

`an_stack_failclosed.py`: every case drives `_analog_overlay`, then compares `submission.csv`
bytes to the pre-run file. **32 cases, 0 failures** (15 hedge, 17 pick5).

| case | hedge | pick5 |
|---|---|---|
| no `submission.csv` | no file created | no file created |
| session guard (7.2 h elapsed) | skipped, bytes kept | skipped, bytes kept |
| missing `pc_mass/off/smiles.npy` | `no PubChem tier asset`, bytes kept | same |
| `TimeoutError` in `build_spectra` | `failed closed: original bytes kept` | same |
| empty window at scoring | 0 candidates, no crash | 0 candidates, no crash |
| NaN neutral + unparseable rows | unchanged rows only | unchanged rows only |
| `os.replace` raises at commit | `failed closed: original bytes kept` | same |
| success | valid file, 4 ids, 1–25 SMILES | same |
| no `BUNDLE` / no ckpt / corrupt ckpt | — | `_pick5_load()` False, amax order kept |
| real sanpier bundle | — | loads; fused order is a permutation and reorders the pool |
| model object broken mid-run | — | `_pick5_score_pool` None, cell keeps amax order |

One cosmetic defect, not a fail-open: when `os.replace` raises, the cell leaves
`submission.analog.<hash>.tmp.csv` behind. The target is untouched; clean it if you care about
workdir hygiene.

The cell's own scoring function is exercised, not only a copy: `an_stack_realpath.py` drives
`_analog_score_one` with the real 11,540-row tier, real spectra records and the real bundle →
`fused_ok True`, and the fused order differs from the amax order. This is how the audit caught the
first version's silent fallback: `_pick5_score_pool` unpacked `(score, smiles, canon)` 3-tuples
while the cell's pool holds `(score, smiles)` 2-tuples, so every task raised and was swallowed into
the amax path. Fixed; without the real-path test the cell would have shipped as a no-op that looks
identical to the shipped merge.

## Time (5,400 s budget)

| stage | cost | 300 tasks | share |
|---|---|---|---|
| pick5 pool-25 stage | ~1.54 s/task (p90 1.70 s) | ~463 s | 8.6% |
| pick5 model load | ~9 s once | 9 s | 0.2% |
| hedge swap | 1.8 ms/task | 0.5 s | 0.01% |

The pick5 stage's cost is not the neural net: the two forward passes are ~26 ms combined. It is
`features.structure` (~70 ms × 25 candidates), which tautomer-canonicalizes each candidate and
computes its InChIKey to reproduce the training features exactly. `an_full.md`'s "~3 ms/task"
times only the forwards and is wrong by ~500×. 1.5 s/task still fits 5,400 s, but it is 8.6% of
the budget for a +0.0008 (n.s.) effect.

## Independent re-runs

* **Hedge, common bench.** Seeds 0 / 20261203 / 7: identical point estimates and CIs, because the
  arm is deterministic and only the bootstrap resamples. Test +0.00399 [0.00100, 0.00798], 32 fired,
  4W/0L. Full +0.00434 [0.00163, 0.00760], 49 fired, 8W/0L.
* **Hedge, alternate split.** Salt `|an_stack_audit_v1`, gate reselected on the alternate fit half
  → `(tau=0.55, delta=0.60)`. Alternate test +0.00729 [+0.00208, +0.01354], 7W/0L; the frozen
  shipped gate on that test half still gives +0.00625 [+0.00208, +0.01146], 6W/0L; full +0.00651
  [+0.00326, +0.01031], 12W/0L. The effect grows on the alternate split; the zero-loss property
  holds on both.
* **Pick5.** New bootstrap seeds 11 / 20261203 / 7 on the stored per-arm ranks: warm
  [0.00542, 0.04892] / [0.00575, 0.04859] / [0.00583, 0.04959]; pool-25 [0.00041, 0.04634] and a
  seed where the lower bound touches −0.00017. Cold stays negative at the lower bound.
* **Pick5 on a second, independent list set.** The 307-list bench comes from a different source
  (v66-SIM shards, molecule ids `m_s*`) than the an_full 100 (big_depth InChIKey14 keys) and gives
  +0.00081 [−0.00109, +0.00326], which is the number I believe.

## What I would ship

1. **No stack.** The stack is hedge + noise; pick5 on top of hedge is −0.0003.
2. **No pick5.** The gain is tier coverage and the shipped amax merge already captures it; the
   selector adds 3 rows per 100 and costs 8.6% of the budget.
3. **Hedge optional.** If the analogue overlay stays, hedge is free (+0.004, 0 losses, 2 ms,
   fail-closed). If the overlay is dropped because it is −0.06 on the real base, hedge goes with it
   — it has nothing to reorder.
4. The open question I could not settle inside this audit: the v66-SIM base already carries
   structural-analogue evidence (`analog_struct` family, `f_lib_*` features), so the −0.06 is
   "overlay on a pipeline that already exploits analogues". That is exactly the stacking question,
   but it is not the same base the analog notebook uses; the add-on's own host bench is far weaker
   (0.030) and does not represent the submission.

## Files

| file | purpose |
|---|---|
| `an_stack_sim_bench.py` → `work/an_stack_sim.json` | common bench, four arms |
| `an_stack_sim_stats.py` → `work/an_stack_sim_stats.json` | paired bootstrap, wins/losses, dump check |
| `an_stack_ownkey.py` → `work/an_stack_ownkey.json` | own-key / tier-coverage decomposition |
| `an_stack_rerun.py` → `work/an_stack_rerun.json` | hedge seeds + alternate split, pick5 new-seed CIs |
| `an_stack_failclosed.py` → `work/an_stack_failclosed.json` | 32 fail-closed cases |
| `an_stack_realpath.py` | drives the cell's own `_analog_score_one` on the real tier + bundle |
| `an_stack_time.py` | pick5/hedge cost and the fingerprint breakdown |
| `an_pick5_cell.py` | drop-in cell, model from `globals()['BUNDLE']`, pure-amax fallback, fail-closed |
| `an_hedge_cell.py` | shipped hedge drop-in (`tau .55`, `delta .50`) |
