# AN_POPISO — is "the truth is the more popular isomer" a real signal or a base rate?
analysis/deepseek/an_iso75.md found: in the 75 hard misses, where both have a PubChem popularity value, the truth is more
popular than the wrong rank-1 in 50/61 pairs. Popularity is NOT a spectral library, so it may transfer to the board better
than library rules (which transfer at about 2%; see an_gold.md, an_mix.md).
1. Base rate: on work/out_v69-fair{0,1,2} (234 molecules, rank_rows.parquet; popularity from pool_popularity.csv — find it),
   for molecules where rank 1 IS the truth, how often is rank 1 more popular than the best same-formula candidate at
   ranks 2-5? If the rate is also about 80%, the signal is a base rate: write NO-GO and stop.
2. If not: preregister ONE rule (e.g. promote a same-formula rank 2-5 candidate over rank 1 when its popularity is k times
   higher; fix k on the md5 fit half). Report test-half tie-averaged dMRR@25 with bootstrap CI, W/L.
3. Check the rule on bench_npc (work/r1bench/bench_npc.json, 1016 molecules, not in MSG train) too, against its own
   popularity shortcut. Is popularity already inside the shipped fused score? Find where (kaggle/p524) and say how strong.
4. Write analysis/deepseek/an_popiso.md (<= 500 words). Line 1 = PENDING while working.
No edits to kaggle/ or HANDOFF.md. No pushes, no submits. Do not use gl/ice columns as signals (memorised).

ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.
