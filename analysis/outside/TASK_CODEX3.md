# TASK_CODEX3 — one new isomer discriminator, tested on 1,016 clean molecules
First read C:/Users/adity/.claude/skills/antialgorithm/SKILL.md and follow it (required). Then read analysis/OUTSIDE_BRIEF.md,
analysis/deepseek/an_gold.md (where the points are), analysis/deepseek/an_swap.md (the clean bench) and
analysis/outside/codex_ideas1.md (your earlier ideas).
Facts: the remaining gold gap (0.524 -> 0.535, ~3 molecules) lives in same-formula natural-product isomers that no current
signal (neural FPNet, GLACIER, ICEBERG, view ranks, polarity views) puts at rank 1. Rank-1 swap rules and gates are DEAD
(board transfer ~2%). Clean bench: work/r1bench/bench_npc.json = 1,016 NP molecules, truth + same-formula rivals,
0 truths in the MassSpecGym train fold; neural scores in work/r1bench/scores_neural_best_validation_model_npc.json
(see analysis/deepseek/an_swap.md for how it was loaded). Spectra: find them via the bench file / work/r1bench/.
Do:
1. "Defaults rejected": 3 isomer-discrimination methods most people would try first, and why not here.
2. Pick ONE discriminator that uses evidence the current stack does not: CPU only, runs offline, no NIST, no model trained
   on MassSpecGym train-fold molecules. It must score each candidate against the query spectrum. Say in one sentence which
   fact about these NP isomers makes it fit.
3. Build it under analysis/outside/codex3/ and run it on bench_npc. Report: truth top-1 rate and MRR alone; and fused with
   the neural score (z-sum, weight frozen on an md5 fit half), on the test half, with molecule bootstrap 95% CI.
   Count rank-1 wins/losses vs neural alone.
4. Write analysis/outside/codex_iso3.md (<= 700 words). Verdict GO only if the fused test-half CI is above 0.
Rules: no edits to kaggle/ or HANDOFF.md, no Kaggle pushes or submits. Line 1 = PENDING while working.
