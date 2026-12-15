# TASK R10_FULL — decisive offline test of the p531dp deep stage on FULL pools and sanpier-held-out truths
Rules: write only under analysis/deepseek/. Never touch kaggle/ or HANDOFF.md. No Kaggle push/submit. Max 2 python workers.
Read SKILL_RULE.txt (antialgorithm). Report analysis/deepseek/r10_full.md, first line GO/NO-GO. Random control for every arm.
Context: r9_tims_pipe.md (GO on capped-2000 pools; 93/104 truths in sanpier train). Kaggle cell = analysis/deepseek/deep_cell.py.
1. Rebuild same-formula pools UNCAPPED for the 104 timsTOF queries from the PubChem tier
   (analysis/deepseek/work/an_time_e2e/input/pc_mass.npy/pc_off.npy/pc_smiles.npy, ±2 ppm, formula check; cap 20000 by md5
   exactly as deep_cell.py DP_WIN_CAP). Run the exact 3 stages (sanK 500 and 1000, depth 100), best_validation ckpts.
2. Add a sanpier-HELD-OUT set: timsTOF (or any) train.parquet molecules that are NOT in sanpier's train split
   (ext/sanpier__casmi-spectrum-model-v1/spectrum_split_manifest.parquet: validation/test) AND not in jnliang cv_train_mask
   training (see r8_tims.md). Aim n>=60. Same pipeline, full pools. This is the honest number.
3. Report kept0, kept1, top1/top3/top25 over all queries, per pool-size bucket, and plug the pmf into r8_slots_model.py
   for ranks 2/4/6 insertion. Also report seconds per molecule per stage.
