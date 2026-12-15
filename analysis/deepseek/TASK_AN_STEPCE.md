# TASK_AN_STEPCE — kill test: drop stepped-CE ("20,40,60") rows from score averages
Read analysis/deepseek/ideas4_A_nglm.md (the idea + its a4_*.py scripts) and analysis/deepseek/ideas4_A_subq.md (it says
stepped rows are separate acquisitions, and analysis/deepseek/ce.md measured per-CE alternatives at -0.045..-0.079).
Claim to test: averaging a candidate's score over ALL of a molecule's rows, including stepped-CE rows, hurts ranking;
dropping stepped rows when the molecule also has single-CE rows helps.
1. bench_npc (work/r1bench/bench_npc.json; per-row neural scores are dumped in analysis/deepseek/ideas3/glm/dump_npc.pkl,
   code analysis/deepseek/ideas3/glm/*.py). Find which bench rows are stepped (CE list len > 1). Count molecules with both
   stepped and single rows.
2. Arms (molecule score = mean over rows of the per-row channel): S0 all rows (baseline); S1 drop stepped rows when single
   rows exist; S2 down-weight stepped rows by w (grid fixed before test: 0, 0.25, 0.5). Do it for the neural channel, and
   for GLACIER/ICE if per-row values exist (say if not). Final rank = the bench's usual z(sc)+z(gl)+z(pop) fusion.
3. md5 fit/test halves, tie-averaged dMRR@25 on test, bootstrap CI, rank-1 W/L, PLUS the random-jitter control (>=100
   draws, same grid, fit-selected). Report on the subset with stepped rows too.
4. Write analysis/deepseek/an_stepce.md (<= 350 words). Line 1 = PENDING, then GO / NO-GO. GO only if test CI > 0 AND
   the arm beats the jitter control. Name the p524 cell/line to change (cell_40 _fw_* spectra selection is the easiest).
Rules: write only under analysis/deepseek/; never edit kaggle/ or HANDOFF.md; never push or submit.
ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.

CONTROL (required): tie-averaged MRR@25 is convex in rank, so small random score jitter alone gains ~+0.003 (ideas3_dsv4f.md). Every arm must also report a random-jitter control (same lambda grid, >=100 draws, fit-selected) and beat it.
