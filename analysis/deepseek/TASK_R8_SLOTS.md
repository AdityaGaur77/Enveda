# TASK_R8_SLOTS — where to insert deep-rescored outsiders without hurting present truths
Read BRIEF_1208.md and own_research_1208.md. Plan: for each hidden molecule (skip library_max >= 0.825), take the
rank-1 formula, pull ALL same-formula candidates from the PubChem tier (+-10 ppm), score with CP (+V11), and insert the
best-scoring candidates that are NOT already in our 25 into the list. Inputs to the model of the board:
- board base rates at 0.531: truth absent from our 25 in ~39% of molecules; present ~61%; MRR ~0.531. Estimate the
  rank distribution of present truths from analysis/deepseek/an_gold.md / budget.md / absent.md (cite numbers).
- deep-rank distribution of the truth among same-formula candidates: analysis/deepseek/work/r8_full.pkl (main session
  writes it: rows with qk, keys, cp, v11, san per candidate; truth = candidate whose key == qk) and
  work/r5_analysis_300_deep300.json; P(truth in formula pool) ~0.85-0.88.
- For molecules where the truth IS in our 25, the deep top-k outsiders are by definition wrong.
Model: choose insertion slots S (e.g. {2}, {3,5}, {2,4,6}, {21..25} replacing the tail, or "insert at rank 2 only if
deep z-margin of outsider over our rank-1 > t") and compute expected dMRR on 400 molecules = gain on absent molecules
(outsider is truth) - loss on present molecules (truth pushed down one slot per insertion above it). Also the variant
that uses the deep score to RE-ORDER our own ranks 2-25 together with outsiders (KEEP1). Give the best policy, its
expected dMRR with an interval from the bench uncertainty, and the break-even deep precision for each policy.
Report: analysis/deepseek/r8_slots.md.
ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.

CONTROL (required): tie-averaged MRR@25 is convex in rank, so small random score jitter alone gains ~+0.003 (ideas3_dsv4f.md). Every arm must also report a random-jitter control (same lambda grid, >=100 draws, fit-selected) and beat it.
