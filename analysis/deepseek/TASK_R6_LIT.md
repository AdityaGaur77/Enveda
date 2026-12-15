# TASK_R6_LIT — literature mining for cheap rank-1 decision rules
Read analysis/deepseek/BRIEF_1208.md (what the pipeline is; board facts). Then read these papers (use web fetch):
- arXiv 2603.10950 (selective prediction for MS structure retrieval: when to trust rank 1)
- arXiv 2611.40614 (MS-AGG: learning to aggregate annotation scores)
- arXiv 2602.16507 (objective mismatch in MS/MS retrieval)
- bioRxiv 10.64898/2026.01.27.702086 (FLARE fine-grained alignment)
- arXiv 2606.19624 (MassSpecGym in the wild: evaluation pitfalls)
For each: the one idea that could be added to OUR pipeline in < 80 lines and < 30 GPU-min with the scorers we already
run (ICEBERG, GLACIER, V10, V9, CrossPhys, V11, sanpier v1, FPNet, library cosine). Say exactly where it plugs in
(e.g. a gate on the neural rank-1 swap in analysis/outside/p531s_decoded/cell_41.py), its expected sign, and why it is
NOT one of the things already closed (see BRIEF_1208.md and HANDOFF.md closed lists: graft/GEMS, GLACIER fine-tunes,
popularity, more seeds, tail/backfill). Rank the ideas. Be concrete; no generic advice.
Report: analysis/deepseek/r6_lit.md.
ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.

CONTROL (required): tie-averaged MRR@25 is convex in rank, so small random score jitter alone gains ~+0.003 (ideas3_dsv4f.md). Every arm must also report a random-jitter control (same lambda grid, >=100 draws, fit-selected) and beat it.
