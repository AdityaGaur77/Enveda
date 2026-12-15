# TASK_AN_NEGLIB — kill test for ideas4_C_nemo.md (negative-mode library scorer)
Read analysis/deepseek/ideas4_C_nemo.md and analysis/deepseek/an_neg.md first.
The 0.997 top-1 figure there is leaky: the same compound (same inchikey14) has other spectra in train.
1. Does p524 ALREADY library-match negative-mode spectra? Grep analysis/outside/p524_decoded/ cells for library /
   library_max / massbank / extlib / train spectra matching and say which cells cover negative mode. If yes, the idea is a
   duplicate: say so and stop with NO-GO.
2. Are the 400 test inchikey14s in train? (data/test.parquet has no labels; check the design via HANDOFF.md "class" mix
   notes and analysis/deepseek/big_identity / casmi26 class notes.) If test truths are mostly NOT in train, a train-library
   match cannot return them at rank 1.
3. Honest held-out test: for 300 train negative-mode molecules, remove ALL spectra of that inchikey14 from the library, then
   score with 5 ppm + cosine. Report how often the top hit is the right inchikey14 (should be ~0) and how often the top hit
   is a same-formula isomer. Compare with the analog channel in an_neg.md.
4. Write analysis/deepseek/an_neglib.md (<= 300 words). Line 1 = PENDING, then GO / NO-GO.
Rules: write only under analysis/deepseek/; never edit kaggle/ or HANDOFF.md; never push or submit.
ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.

CONTROL (required): tie-averaged MRR@25 is convex in rank, so small random score jitter alone gains ~+0.003 (ideas3_dsv4f.md). Every arm must also report a random-jitter control (same lambda grid, >=100 draws, fit-selected) and beat it.
