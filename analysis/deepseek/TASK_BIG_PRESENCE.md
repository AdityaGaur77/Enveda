# Big idea job D: which database holds the missing truths?
Read `analysis/deepseek/TASK_BIG_COMMON.md` first. GLM works on virtual derivatives (VT) in parallel - do NOT
repeat that; you do real databases. Your isomer study concluded the gap must come from candidate presence.

Questions, on leak-free molecules (sanpier validation split; timsTOF stratum separately):
1. Which candidate sources does `kaggle/a511-nist/casmi26-a511-nist.ipynb` use to build lists (PubChem pool,
   COCONUT, LOTUS, library structures, VT, ...)? List them with the dataset names.
2. For truths NOT in any list (class 3, reproduce the class-3 set from `analysis/class3/` or r1bench), check
   which local structure sets contain them: `ext/lotus`, `ext/prvsiyan__coconut-casmi26-candidates`,
   `ext/yangkuangou__coconut-2026-10-casmi26-keys`, `ext/prvsiyan__chebi-lipidmaps-casmi26`, `data/analyticon`,
   `data/selleck`, `ext/pubchem_sources`, `ext/massbank`, `ext/extlib2`, `ext/extlibA` (match by scorer key).
3. For each source: how many class-3 truths it holds, and how many SAME-MASS decoys it would add per molecule
   (more decoys = rank dilution; this is why the wide PubChem pool failed).
4. Best route: a source with high truth hits per decoy. Estimate the gain as in TASK_BIG_COMMON.md, using the
   rank the truth would get among those decoys (use the pipeline's `frag_def`-style or any local scorer you can
   run cheaply; say which).
Write `analysis/deepseek/big_presence.md`.
