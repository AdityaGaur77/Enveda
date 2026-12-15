GO

# Codex3: collision-energy fragmentation paths

Defaults rejected: (1) another neural/view ensemble is not useful here because FPNet, view ranks, polarity views, and the existing forward models already fail on the same rank-1 isomers; it adds correlated scores, not new evidence. (2) A GLACIER/ICEBERG or MetFrag-style whole-spectrum rerank is rejected because the clean bench already showed forward-model swaps and generic fragment scores do not transfer from MassSpecGym-seen molecules. (3) A train-spectrum/library nearest-neighbour discriminator is rejected because it is unavailable for genuinely novel candidates, risks train-fold memory, and the brief’s clean audits already found library/analog wins unstable.

Discriminator: collision-energy fragmentation-path score (CE-FPS). For each candidate, RDKit enumerates the intact molecule and all one-bond-cut connected fragments, retaining atom masks and exact neutral masses. Each query peak is matched at 5 mDa after the observed adduct/proton shifts. The score is 0.35 times intensity-weighted explained coverage plus 0.65 times a connectivity score: when a higher-CE peak matches a child fragment, it earns credit only if a lower-CE, heavier matched fragment contains that child’s atom mask. Unlabelled or single-CE queries still receive the coverage score, so every candidate is scored. This is CPU-only, offline, uses no NIST data, and uses no model trained on MassSpecGym train-fold molecules. It fits these NP isomers because same formula fixes precursor mass but connectivity controls which bond-cut fragments can persist as parent→child paths as collision energy rises.

Implementation is under `analysis/outside/codex3/`: `cascade_discriminator.py` and `run_bench.py`. The run used `work/r1bench/bench_npc.json` and the supplied neural scores. The md5 parity split has 493 fit and 523 test molecules; only the fit half selected the fusion weight from a fixed grid. Within each molecule, fusion is `z(neural) + 0.80*z(CE-FPS)`.

Results (truth is always in the 2–31 candidate list):

| system | population | top-1 | MRR@25 |
|---|---:|---:|---:|
| CE-FPS alone | all 1,016 | 32.97% | 0.48499 |
| neural alone | test 523 | 14.15% | 0.29393 |
| neural + CE-FPS | test 523 | 15.30% | 0.32411 |

Against neural alone on the untouched test half, the fused list has 37 rank-1 wins and 31 losses. Paired molecule bootstrap (10,000 resamples, seed 0) gives ΔMRR@25 = +0.03017, 95% CI [+0.00700, +0.05358]. The interval is above zero, so the verdict is GO for a larger clean, train-fold-excluded validation and an integration trial. This is an offline discriminator result, not a leaderboard claim.
