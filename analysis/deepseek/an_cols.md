# AN_COLS — the "unfused 268 columns" premise is false in v69-fair; the one live unused column is popularity, already NO-GO

## Defaults rejected

1. **Fit a threshold on the 268 columns and swap rank 1/2.** That is the `an_gate` reflex (34 arms, none positive on frozen halves), and the 75 are selected on "the truth lost", so a fitted cut is circular. The scan instead orients on the fit half and scores the test half.
2. **Train a model on the unused columns.** v67 already is that model: `NEWRK_MODE=1` feeds all 252 `f_*` columns to `newranker_npfree.json`, and the dumped feature set is exactly the model's 252 inputs. A new model would re-learn v67.
3. **Read the 75 as a clean bed.** The shipped rank-1 here is chosen partly by GLACIER/ICEBERG, memorised on 202/234 molecules (`an_gold`). Pair numbers below are judge numbers, not board forecasts.

## What feeds the shipped order

`v_rank` (engine-1 order) and `e_rank` make `fused_score`; `gl` (= mean of `gl_main/gl_stock/gl_x0`) and `ice` re-rank. The 252 `f_*` columns feed `v_rank` through the new ranker; the log reports "252 features, mode 1, failed 0", and scoring those columns reproduces the rank-1 and tracks `v_rank` (Spearman −0.94/−0.68).

Unused per-candidate columns: `pc_rank`; pool popularity `pop` in `eng1_rows` (the `POOLPOP_MU` re-rank is overwritten by the new ranker); `pop` in `rank_rows`, which is **null by construction** (`FINAL_POP_LAM=0`, 0/2881 non-null); `lib_max` is a molecule-level gate, so it is constant within a molecule (pair accuracy 0.5). Dropped: `gl*`/`ice*` (memorised) and `old_score`/`old_rank` (the old ranker was trained on these np rows, `HANDOFF` 2026-10-19; it scores 0.889/0.889).

## Scan (75 hard pairs, 93 correct-rank-1 controls, md5 halves)

| column | hard fit | hard test | break on correct-r1 |
|---|---|---|---|
| pool pop (`e1_pop`) | 0.769 [0.615, 0.923] | 0.857 [0.743, 0.971] | 0.000 / 0.067 |
| `pc_rank` | 0.603 [0.544, 0.676] | 0.561 [0.512, 0.622] | 0.321 / 0.352 |
| 20 varying zero-gain `f_*` | ≤0.52 | ≤0.64 | n/a |

Pool popularity is the only unused, non-memorised passer. Its pairs are all pool-vs-pool (generated candidates carry no value): 61/75 hard pairs and 49/93 controls have both values. `f_derivation__dp_min_steps` reaches 0.639 on test but 0.519 on fit, so it fails the both-halves bar. Ten more zero-gain `f_*` columns are constant in the dump (0.5).

## Frozen fusion test (pool popularity, λ = 1.0, same-formula z-sum)

Test half, n = 126: MRR@25 0.6474 → 0.8644, **dMRR +0.2170 [+0.1714, +0.2643]**, rank-1 W/L **44/0**. 39 of the 44 wins are pool-vs-pool; 5 demote a generated rank-1.

## Why this is not a new channel

`an_popiso` measured the same popularity signal at +0.2147 on this judge, then reversed it on the clean bench (−0.0779, W 8/L 80) and closed it as NO-GO: the gain is "popularity is un-cashed at the top pair", and the board's p524 already consumes popularity. Two different rules landing within 0.002 is a consistency check, not a discovery.

No ship. No edits to `kaggle/` or `HANDOFF.md`.

Data: `analysis/deepseek/work/an_cols_scan.csv`, `an_cols_fuse_e1pop.csv`, protocol `an_cols_prereg.md`.
