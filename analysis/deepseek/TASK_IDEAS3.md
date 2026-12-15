# TASK_IDEAS3 — new ideas after the popularity probe failed
Goal: CASMI26 MRR@25 (InChIKey14). Our best board score is 0.524 (kaggle/p524). Gold is ~0.540.
New fact: promoting more-popular same-formula isomers scored 0.460 (-0.064). So the hidden test truths are often rare isomers.
Read HANDOFF.md (first 200 lines) and the NO-GO list there. Do NOT repeat: popularity priors, peak-dropout, tautomer-max,
diagnostic-ion rules, CE fragmentation paths, ring/positional priors, consensus spectrum, batch recurrence, hub deflation.
1. Propose 5 ideas that are different in kind (not 5 rerank features). For each: one line why it fits THIS data.
2. Pick the cheapest one and run a kill test on work/r1bench/bench_npc.json (primary judge; md5 fit/test halves,
   tie-averaged dMRR@25, bootstrap CI, rank-1 W/L).
3. Write analysis/deepseek/ideas3_<your model short name>.md (<= 500 words). Line 1 = PENDING while working.
Rules: write only under analysis/deepseek/; never edit kaggle/ or HANDOFF.md; never push or submit to Kaggle.
ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.
