# TASK R11_BIGPOOL — fix stage-0 recall on big same-formula pools (reuse your R10_FULL data)
Rules: write only under analysis/deepseek/. Never touch kaggle/ or HANDOFF.md. No push/submit. Max 2 python workers.
Read SKILL_RULE.txt. Report analysis/deepseek/r11_bigpool.md, first line GO/NO-GO. Random control for every arm.
R10_FULL: pools >10000 keep only 26/40 at sanpier top-500 and top25 24/40; 7/104 truths lost to the ±2 ppm/20000 window cap
(the Kaggle cell now uses ±5 ppm and cap 40000: check how many of the 7 come back).
Arms (honest 66 set AND the 104 set, full pools): (a) adaptive sanK = clip(0.08*pool, 500, 1500); (b) stage-0 = z(sanpier)
+ w*z(log popularity pc_ik14 prior) for w in {0, .25, .5}; (c) stage-0 = sanpier with best_validation vs final_model.pt
(the Kaggle cell loads best_validation_model.pt; on Kaggle final_model.pt is the full refit); (d) CP depth 100 vs 150.
Report kept0, kept1, top1, top25, MRR, seconds per molecule. Recommend one config with its cost.
