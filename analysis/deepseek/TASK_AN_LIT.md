# AN_LIT — what do winners of similar contests do that we do not?
Read analysis/OUTSIDE_BRIEF.md and the "Research closed" lines at the top of HANDOFF.md (first block only).
Use web search / web fetch. Find: (a) Kaggle discussion posts and public write-ups for "Enveda CASMI 2026" (top-team hints),
(b) CASMI 2016/2017/2022 winning methods, (c) 2024-2026 papers on ranking SAME-FORMULA constitutional isomers from MS/MS
(the remaining loss: 71/75 hard misses are same-formula isomers; see analysis/deepseek/an_iso75.md).
For each idea: mechanism, source URL, public data/model needed, runs offline on Kaggle (no internet, T4, 9 h)?, and
whether it is already in the closed list. Drop anything closed.
Write analysis/deepseek/an_lit.md (<= 700 words): ranked table, then the single idea you would test first and how to judge it
on work/out_v69-fair (real pipeline top-25, tie-averaged MRR, md5 fit/test halves). Line 1 = PENDING while working.
No edits to kaggle/ or HANDOFF.md. No pushes, no submits.

ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.
