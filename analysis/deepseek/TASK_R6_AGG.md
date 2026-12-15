# TASK_R6_AGG — do the six e160 scorers average spectra badly? (robust per-spectrum aggregation)
Read analysis/deepseek/BRIEF_1208.md. Code: analysis/outside/p531s_decoded/cell_37_dec0.py (e160 fusion: ICE, GL,
V10, V9, CP, V11) and kits in ext/jnliang__casmi26-scorer-*/. A molecule has 1-~10 spectra (adducts, CEs, stepped CE).
1. For EACH scorer, find exactly how per-spectrum scores become one molecule score (mean? max? first spectrum? only
   [M+H]+?). Quote file:line. List which spectra each scorer ignores (adduct/polarity/stepped CE).
2. Using real test.parquet structure (data/test.parquet visible rows only for shapes) and train-like molecules, estimate
   how often a molecule's scorer ranks disagree across its spectra, and whether a robust aggregator (median, trimmed
   mean, per-group median as in E1: analysis/outside/r1208b_casmi26-e1-multispectrum-adjudication-541/cell_39.py,
   rank-average across spectra) changes the rank-1 pick. Use a leak-clean set (external library molecules whose
   inchikey14 is NOT in data/train.parquet; or np-examples for scorers that never saw them — see an_xaudit.md).
3. Give the smallest code patch (cell + line) that would switch one scorer to the best aggregator, and its expected sign.
Report: analysis/deepseek/r6_agg.md.
ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.

CONTROL (required): tie-averaged MRR@25 is convex in rank, so small random score jitter alone gains ~+0.003 (ideas3_dsv4f.md). Every arm must also report a random-jitter control (same lambda grid, >=100 draws, fit-selected) and beat it.
