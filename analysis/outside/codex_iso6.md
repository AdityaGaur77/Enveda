Defaults rejected

NO-GO

I used the CPU CE-FPS scorer in `analysis/outside/codex3/cascade_discriminator.py`. The v69 engine-1 route was not locally runnable: its runner resolves Kaggle-only FPNet weights and `newranker_npfree.json`, neither of which is present. CE-FPS takes only candidate SMILES plus the supplied spectra and does not use truth labels.

The audit covered 234 molecules and the shipped top five (1,170 candidates), using all matching spectra in `analysis/outside/rebuilt_queries`. For each of three masks, I zeroed the j-th strongest positive-intensity peak in every query spectrum, rescored all five candidates, and defined stability as the candidate’s worst competition rank across masks. The preregistered rule was fixed before looking at outcomes: swap shipped ranks 1 and 2 iff they share a formula, rank-1 stability is greater than 1, and rank-2 stability is 1. No parameter was fitted; the md5 fit half (107 molecules) was used as the preregistration check.

Fit: 4 wins, 2 losses, 101 ties; dMRR@25 +0.00935, bootstrap 95% CI [-0.01402, +0.03271]. Frozen test (127): base MRR@25 0.63491, rule MRR@25 0.63885, dMRR@25 +0.00394, bootstrap 95% CI [-0.01575, +0.02362], W/L 4/3 (120 ties). The CI crosses zero, so the required GO condition fails.

There were 18 fires (8 fit, 10 test). Rank-2 truths occurred in 8/18 fires (44.4%), versus 71/234 overall (30.3%) and 63/216 non-fires (29.2%): a numerical enrichment, but not enough evidence to deploy the rule. Scores and the reproducible evaluator are in `codex6_scores.parquet`, `codex6_results.json`, and `codex6_eval.py`. No Kaggle files or `HANDOFF.md` were edited.
