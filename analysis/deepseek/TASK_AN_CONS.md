# AN_CONS — consensus spectrum across collision energies: kill test first
Read analysis/deepseek/an_lit.md ("The one to test first"). Do its Stage 0 and, only if positive, Stage 1-4, exactly as written there.
First find out how the shipped pipeline (kaggle/p524/casmi26-p524.ipynb and its decoded cells under analysis/outside/p524_decoded)
already combines the several spectra of one molecule before FPNet/ranker scoring (merge? average? max? first only?).
If it already builds a consensus/merged spectrum, say how, and stop with NO-GO unless your version differs in a way that matters.
Pairs: analysis/deepseek/work/iso75_final.csv; spectra: analysis/outside/rebuilt_queries, work/msgpt/sim{k}_test.parquet.
Write analysis/deepseek/an_cons.md (<= 500 words). Line 1 = PENDING while working. GO only if test-half CI > 0.
No edits to kaggle/ or HANDOFF.md. No pushes, no submits. Do not use gl/ice columns as signals.

ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.
