# CASMI26 ideas: two clean tests

## Defaults rejected

1. More GLACIER/ICEBERG score blending: the clean audit says 202/234 v69-fair truths are in the MassSpecGym train fold, so stock forward scores can reward memorisation. This pass does not use those scores as a test signal.
2. Another fusion-weight or late-list sweep: the brief and 217-arm board history say these usually reshuffle the same top-25 evidence, while p524 already has a targeted weak-molecule policy.
3. A generic de-novo/analog generator: the brief says roughly 40–45% of truths are absent from the candidate list, but prior analog, graft, and one-shot generation work either displaced correct candidates or reused the same leak-prone forward scores.

## Five ideas

| idea / kind | mechanism; why it fits here | p524 cell; GPU; cheap leak-free test |
|---|---|---|
| View-top3 concentration (signal + decision rule) | `f_model_views__sp_top3_frac` counts how often a candidate lands in the top three across the model-view block. Swap rank 1/2 only when rank 2 has a clear concentration advantage. This is candidate-level stability, not the closed engine-vote or adduct-agreement rules. | After cell 44, using the per-candidate evidence map produced by the engine stage; preserve the list on missing features. 0 GPU minutes. Run on the MSG-train-free v69-fair molecules, md5 split. |
| Fragment-mixture discriminability (signal) | `f_frag2__mix_rank` is a rank from the mixed fragment-evidence block. Promote rank 2 only when it beats rank 1 by a margin, using the fragment mixture as an independent tie-breaker rather than another global blend weight. | After cell 44, export this feature with the final candidates; no new model. 0 GPU minutes. Same clean v69-fair pair test. |
| Adduct-conditional neutral-loss prior (data source) | Build a small loss-frequency table from `train.parquet`, keyed by adduct/mode and neutral-loss mass, then reward only chemically available losses in each candidate. It adds fragment chemistry without exact-formula filtering. It fits timsTOF’s ten recorded adducts and can be disabled for missing adducts. | Add a feature beside the fragment features before the final merge (cell 21), then leave the rank-1 guard in cell 44. ~3 GPU minutes for inference. Hold out InChIKey-14 families and test only MSG-free v69-fair rows. |
| Query-quality routing (decision rule) | Use peak count, adduct count, and collision-energy count to choose between the existing derivation and fragment channels: dense multi-view queries may use the parent-support score; sparse single-view queries keep the incumbent. This is a routing rule, not a new score blend. `f_q_npeaks`, `f_n_query`, and `f_n_pos/f_n_neg` are already exported. | Add a small route flag before the final merge (cell 39); cell 44 applies it fail-closed. ~1 GPU minute. Fit the route threshold on one md5 half and report the other. |
| Formula-window slot accounting (metric bookkeeping) | Within each formula group, reserve only one slot for candidates with the same metric identity and spend freed slots on distinct identities already in the frozen pool. It targets the competition’s first-block InChIKey metric rather than chemistry. It is worth checking only after verifying that the current 25 lists still contain nontrivial identity duplicates. | Audit and apply immediately before cell 44. 0 GPU minutes. On MSG-free rows, compare identity-normalised MRR with and without the bookkeeping, with no new candidates. |

## Cheap-test results

The script `analysis/outside/codex1/run_tests.py` merges the three v69-fair shards, removes MassSpecGym-train truths, chooses a threshold only on the md5 fit half, and evaluates the untouched half. A swap changes MRR@25 by +0.5 for a rank-2 truth and −0.5 for a rank-1 truth; the interval is a molecule bootstrap over per-molecule deltas.

Results from the run:

| rule (threshold fit on md5-fit) | fit wins/losses | fit dMRR@25 (95% bootstrap CI) | test wins/losses | test dMRR@25 (95% bootstrap CI) |
|---|---:|---:|---:|---:|
| view-top3 concentration (`delta > 0`) | 5/0 | +0.1389 [+0.0556, +0.2500] | 3/1 | +0.0714 [−0.0714, +0.2143] |
| fragment-mixture discriminability (`rank-advantage > 0.1`) | 3/1 | +0.0556 [−0.0556, +0.1667] | 0/1 | −0.0357 [−0.1071, 0.0000] |

The test half has only 14 molecules; the view gate fires on five and the fragment-mixture gate on two. The first looks encouraging but fragile; the second loses. Neither confidence interval establishes a positive effect.

## Ship decision

None is solid enough for a GPU test. View-top3 concentration is the better follow-up (3/1 on the clean test half), but its interval crosses zero; fragment-mixture discriminability is a no-go (0/1). The 32-molecule MSG-free bench is useful for rejecting leak-driven wins, not for claiming a leaderboard gain.
