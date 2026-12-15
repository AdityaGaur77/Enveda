# TASK_R5_BLIND
First read analysis/deepseek/BRIEF_1208.md.
ICE-blind lists (no ICEBERG/GLACIER score: negative-only molecules, unsupported adducts) are where p531's swap gained.
Count them in data/test.parquet by the p531 rules (read the coverage code in analysis/outside/p531s_decoded/). For these
lists, which other signals exist in the p531 pipeline (analog channel, library, the 4 neural scorers, MetFrag-lite
FRAG_GAP)? Measure on train negative-mode data (held-out properly: remove all spectra of the query inchikey14) which
signal best separates same-formula isomers, and whether combining analog + neural beats neural alone for rank 1.
Jitter control required. Report: analysis/deepseek/r5_blind.md.

ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.

CONTROL (required): tie-averaged MRR@25 is convex in rank, so small random score jitter alone gains ~+0.003 (ideas3_dsv4f.md). Every arm must also report a random-jitter control (same lambda grid, >=100 draws, fit-selected) and beat it.
