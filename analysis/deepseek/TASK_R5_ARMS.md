# TASK_R5_ARMS
First read analysis/deepseek/BRIEF_1208.md.
Harvest every BOARD-measured arm on the p524 -> e160 -> 0.531 lineage from ref_notebooks/1208/*/*_md.txt (and their code
comments), HANDOFF.md, and alexchilton's "79 arms" notebook. Table: notebook, knob/change, value, public LB, base LB.
Then list the untested neighbours of the newest mechanisms (neural rank-1 swap knobs C2_CAP, C2_LIB_GUARD, k-of-4
agreement, challenger depth; KEEP1 lock; 6-model fusion weights; H1N1 vs AS355; TOP_NEIGHBOURS) and rank them by expected
board gain with a reason from the table. Report: analysis/deepseek/r5_arms.md.

ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.

CONTROL (required): tie-averaged MRR@25 is convex in rank, so small random score jitter alone gains ~+0.003 (ideas3_dsv4f.md). Every arm must also report a random-jitter control (same lambda grid, >=100 draws, fit-selected) and beat it.
