# TASK_R5_DEEP — can the new neural scorers pull deep truths into the top 25? (leak-free)
First read analysis/deepseek/BRIEF_1208.md and analysis/deepseek/big_depth.md (old result: sanpier scorer put held-out
truths at median rank 623 of a ~14k PubChem +-10 ppm tier; top-25 10%, top-60 18%; NO-GO).
New scorers: jnliang V7 CrossPhys / V9 / V10 fwdfrag / V11 isomercross, code + weights already in
ext/jnliang__casmi26-scorer-*/ (see how p531 calls them: analysis/outside/p531s_decoded/, the e160 fusion cell; search
for v11/v10 loading and scoring code there and in its decoded payloads).
LEAK WARNING: V11 says it was trained on ~90% of data/train.parquet (all formulas). So any truth whose inchikey14 is in
train.parquet is NOT a fair test. Build the held-out set from external library spectra (ext/ extlib GNPS / MassBank
datasets, timsTOF or QTOF, [M+H]+ and [M-H]-) whose inchikey14 is NOT in train.parquet. 150-300 molecules is enough.
1. For each held-out query: candidate pool = same-formula structures from the pools we have (PubChem tier / COCONUT /
   candidate pools used by big_depth: analysis/deepseek/big_depth_*.py, work/ parquet files). Cap 2000 per query; say the
   median pool size and whether the truth is in the pool.
2. Score every candidate with each of the 4 scorers (CPU; say seconds per 1000 candidates) and with their e160 fusion
   (V10 .48, V9 .22, CP .16, V11 .14 on z-scores). Report the truth's rank distribution: top-1/5/25/60, median rank,
   MRR@25, vs a random-order control and vs the old sanpier scorer if quick.
3. Price the board use: if the pipeline rescored the same-formula pool of depth D (100/300/1000) around its leader and
   inserted the top-k fused candidates at ranks 2-25, what MRR gain would that give, given that ~39% of board truths are
   absent from our 25 and ~60% present? Count runtime vs the 9 h limit (400 molecules).
Report: analysis/deepseek/r5_deep.md (GO only if the fused scorer puts held-out truths in the top 25 of a >=300-deep
same-formula pool far more often than big_depth's 10%, with a CI).
ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.

CONTROL (required): tie-averaged MRR@25 is convex in rank, so small random score jitter alone gains ~+0.003 (ideas3_dsv4f.md). Every arm must also report a random-jitter control (same lambda grid, >=100 draws, fit-selected) and beat it.
