# AN_COLS — is there a live channel the fusion never uses? (idea 4 in analysis/deepseek/ideas2_glm.md)
work/out_v69-fair{0,1,2}/rank_rows.parquet and eng1_rows.parquet carry many score columns; only some feed the shipped fusion.
1. List every numeric per-candidate column. Mark which feed final_rank/fused_score (read the v69 code that builds them).
   Drop gl*/ice* columns (memorised) and any column built from the truth.
2. Preregister: for each unused column, pair accuracy = how often it scores the truth above the shipped rank-1 impostor, on
   the 75 hard pairs (analysis/deepseek/work/iso75_final.csv) AND on molecules where rank 1 is correct (must not prefer the
   rank-2 there). Report on md5 fit and test halves separately, 10k bootstrap. A column passes only if >= 0.62 on both halves
   for hard pairs and does not break correct rank-1s more than it fixes.
3. For any passing column: one frozen fusion test, test-half tie-averaged dMRR@25 with CI, W/L.
4. Write analysis/deepseek/an_cols.md (<= 500 words). Line 1 = PENDING while working.
No edits to kaggle/ or HANDOFF.md. No pushes, no submits.

ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.
