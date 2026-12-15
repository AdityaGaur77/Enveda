# TASK_R5_DIFF
First read analysis/deepseek/BRIEF_1208.md.
Exact diff p524 -> p531s and p524 -> p531m (cells added/changed; use analysis/outside/*_decoded/ and diff on the raw
notebooks). For each changed cell: what it does, every tunable constant with its value, and its run-time cost. Find where
the 6-model fusion weights live and what each member's weight is. Flag anything that looks like a bug, a silent no-op on
the hidden rerun (e.g. a stage skipped by a time guard, a missing file, a try/except that swallows), or a stage that
depends on visible-test ids. Report: analysis/deepseek/r5_diff.md.

ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.

CONTROL (required): tie-averaged MRR@25 is convex in rank, so small random score jitter alone gains ~+0.003 (ideas3_dsv4f.md). Every arm must also report a random-jitter control (same lambda grid, >=100 draws, fit-selected) and beat it.
