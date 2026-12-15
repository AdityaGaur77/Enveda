# TASK_R5_TRAIN
First read analysis/deepseek/BRIEF_1208.md.
Feasibility of a NEW or retrained neural scorer for the 6-model fusion in the 6 days left. Find how jnliang trained V7/V9/
V10/V11 (`kaggle kernels list --user jnliang`, dataset descriptions, code inside the datasets). Estimate GPU time per
epoch on a Kaggle T4, data used, and whether same-formula hard negatives (only different-structure isomers as negatives)
were used. Propose ONE concrete training kernel (fork of their notebook + one change) that could give a 7th member or a
better V11, with the expected offline gain measured on a tiny run if possible (CPU, 1 epoch on a subsample). Do not push.
Report: analysis/deepseek/r5_train.md.

ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.

CONTROL (required): tie-averaged MRR@25 is convex in rank, so small random score jitter alone gains ~+0.003 (ideas3_dsv4f.md). Every arm must also report a random-jitter control (same lambda grid, >=100 draws, fit-selected) and beat it.
