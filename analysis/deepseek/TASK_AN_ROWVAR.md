# TASK_AN_ROWVAR — reward score spread across spectra rows (sign flip of IDEAS3 R1)
Read analysis/deepseek/ideas3_glm.md first. Arm R1 (score = mean - lambda*std over a molecule's spectra rows) was
SIGNIFICANTLY negative on the bench_npc test half: -0.0083 [-0.0175, -0.0006], 1W/5L. So the opposite may help:
candidates whose score changes across collision-energy rows are enriched for truth.
1. Reuse analysis/deepseek/ideas3/glm/ code and dump_npc.pkl. Arm R1n: score = mean + lambda*std (lambda > 0), and R1m:
   mean + lambda*(max - mean). Choose lambda on the md5 fit half from a grid that is fixed BEFORE you look at test.
2. Report test half: tie-averaged dMRR@25, bootstrap CI, rank-1 W/L, on bench_npc (primary). If the v69-fair judge has
   per-row scores, report it as secondary (do not decide on it).
3. Check it is not just "more rows = higher std": control for the number of rows (stratify 2 / 3 / 4+ rows).
4. Write analysis/deepseek/an_rowvar.md (<= 400 words). Line 1 = PENDING while working; then GO / NO-GO.
   GO only if bench test-half CI > 0. Name the channel(s) the std is taken over and where in p524 it would plug in
   (look in analysis/outside/p524_decoded/cell_07.py: neural_score = combined.mean(0)).
Rules: write only under analysis/deepseek/; never edit kaggle/ or HANDOFF.md; never push or submit to Kaggle.
ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.
