# TASK_BUDGET — where are the missing points? (decides what "big" can be)
Using the best leak-free offline proxy we have (memory: sanpier holdout + timsTOF held-out molecules; analysis/r1bench,
analysis/isobench, HANDOFF.md "recall study" 11-07, v62 SIM), split the misses of a 0.51x-style pipeline into:
(a) truth not among candidates at all, (b) rank 2-5, (c) rank 6-25, (d) > 25. Then by ion mode (neg ~7%), by class
(in library / in COCONUT / in PubChem only / nowhere = class 3), and by same-mass window size.
For each bucket: the max MRR gain if fixed, and which closed idea already tried it (grep HANDOFF.md).
End with the top 3 buckets where a NEW method (not a knob) could gain >= +0.015 MRR, and what that method would be.
Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first. Be honest: NO-GO is a fine answer.
Write analysis/deepseek/budget.md.
