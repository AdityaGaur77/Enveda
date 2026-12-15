# TASK_R8_TIMS — deep same-formula rescoring on held-out timsTOF natural products
Read BRIEF_1208.md, own_research_1208.md, r5_train.md. Finding to stress-test (R5_DEEP, analysis/deepseek/work/
r5_analysis_300_deep300.json): on 200 external QTOF/Orbitrap molecules NOT in train, same-formula PubChem pools (depth
300), when the truth is in the pool the fused V10/V9/CP/V11 score puts it top-1 32%, top-25 86%, median rank 2.5
(sanpier: median 47). The hidden test is timsTOF natural products, so we need the same number there.
1. From the training scripts / checkpoint_configs.json of the jnliang kits (ext/jnliang__casmi26-scorer-*; r5_train.md
   summarises them) find the molecules each checkpoint did NOT train on (validation / CV fold split, by key or
   formula). Find timsTOF molecules (data/train.parquet ingest_lib enveda-180 or enveda-np-examples, instrument
   timsTOF) held out from ALL checkpoints we use (V7-G XInst, CP head, V11 best_validation + final; V10/V9 optional).
   If "final" checkpoints were refit on everything, say so and use best_validation checkpoints only.
2. Build 100-200 such queries (natural products preferred: COCONUT/LOTUS membership), same-formula pools exactly as
   analysis/deepseek/r5_build_pools.py (PubChem tier +-10 ppm + v2-pool + COCONUT), full pools up to 2000.
3. Score with analysis/deepseek/r8_score.py (env R8_SKIP=v10,v9 keeps it fast; CP + V11 + sanpier) — do not edit
   r8_score.py, copy it if you need changes. Report truth rank in the full pool for CP, V11, z(CP)+z(V11), sanpier:
   top1/5/25, median, MRR@25, by pool size bucket, with bootstrap CI and a random-order control.
Report: analysis/deepseek/r8_tims.md. GO if the CP/V11 deep ranks on timsTOF NPs stay near the QTOF numbers.
ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.

CONTROL (required): tie-averaged MRR@25 is convex in rank, so small random score jitter alone gains ~+0.003 (ideas3_dsv4f.md). Every arm must also report a random-jitter control (same lambda grid, >=100 draws, fit-selected) and beat it.
