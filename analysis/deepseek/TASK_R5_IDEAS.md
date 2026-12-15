# TASK_R5_IDEAS
First read analysis/deepseek/BRIEF_1208.md.
Free search for ONE new idea on the p531 base through your LENS (given in the message). Lenses:
 X disagreement: the 6 scorers disagree on some lists. Is disagreement itself a signal (e.g. lists where they all disagree
   with the leader, or where V11 alone disagrees)? Measure on bench_npc / judge if the scores exist (or proxies).
 Y self-consistency: molecules with spectra in 2+ adducts/modes. Do the scorers pick the same structure from each adduct?
   Use cross-adduct agreement to move rank 1.
 Z model choice: per-molecule choice of which scorer to trust given metadata (adduct, CE, mass, mode, n spectra).
 W what changed most from 0.524 to 0.531: find the step with the most untested room and design a test for it.
Report: analysis/deepseek/r5_ideas_<lens>_<model>.md.

ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.

CONTROL (required): tie-averaged MRR@25 is convex in rank, so small random score jitter alone gains ~+0.003 (ideas3_dsv4f.md). Every arm must also report a random-jitter control (same lambda grid, >=100 draws, fit-selected) and beat it.
