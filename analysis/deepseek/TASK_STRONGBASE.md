# TASK_STRONGBASE — make the bench honest
Problem: work/lamleak/bench.json orders candidates by popularity (MRR 0.40 clean). Our real lists are far stronger, so the
bench over-rewards every fusion change (NLC +0.0137 bench -> <= +0.004 board; more GLACIER weight lost on the board:
p514-gl065 0.513 vs 0.514, and 11-05 GL_LAM 1.5 hurt).
Do:
1. Rebuild the bench base order with the strongest leak-free scorer we have offline (the fingerprint/neural scorer used by
   the frozen pipeline, or sanpier holdout model; see memory casmi26-clean-sim-source, analysis/r1bench). Target base
   MRR close to the real pipeline before fusion.
2. Re-run on CLEAN and NOT_TRAIN: kz [0.5,0.5]; [0.5,0.85]; [0.5,1.0]; [0.65,0.5]; prior 1/(i+2); NLC; NLC+[0.5,0.85];
   top_n 40; [0.65,0.65].
3. Calibrate: board facts are top40 = tie, [0.65,0.65]+NLC+lock (exp369 family) ~ tie, gl065 -0.001. Does the strong-base
   bench now agree with the board? Which queued tests still pass the lam_leak gates?
Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first. Write analysis/deepseek/strongbase.md.
