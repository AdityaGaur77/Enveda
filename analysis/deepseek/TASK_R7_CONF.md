# TASK_R7_CONF — should the neural rank-1 swap fire where the leader is LEAST CONFIDENT?
Read analysis/deepseek/BRIEF_1208.md. Swap code: analysis/outside/p531s_decoded/cell_41.py (_c2_neural, arm a).
Our new variant kaggle/p531cf (read-only for you) keeps the 4/4-agreement rule but orders the 15-list cap by the LOWEST
leader confidence conf = softmax over the fused neural z (lams .48/.22/.16/.14 for V10/V9/CP/V11) of the leader among
the list, instead of by the agreed min-margin. Motivation: arXiv 2603.10950 (softmax confidence / ranking entropy
predicts rank-1 correctness better than top1-top2 gap).
Reuse the R5_SWAPBENCH machinery and caches if present (analysis/deepseek/r5bench/, r5_bench_scorers.py, work/ score
caches; bench work/r1bench/bench_npc.json). Measure, on lists where the 4/4 rule fires:
1. precision of the swap (P(challenger = truth)) and net W-L vs leader confidence decile, and vs margin decile;
2. the cap-15-per-400 arm under three orderings: margin (shipped), confidence (p531cf), and entropy of the fused
   softmax; plus cap 30 for each. Paired bootstrap CI, md5 halves, jitter control as required.
Report: analysis/deepseek/r7_conf.md (GO / NO-GO for p531cf vs shipped ordering; one line on cap 30).
ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.

CONTROL (required): tie-averaged MRR@25 is convex in rank, so small random score jitter alone gains ~+0.003 (ideas3_dsv4f.md). Every arm must also report a random-jitter control (same lambda grid, >=100 draws, fit-selected) and beat it.
