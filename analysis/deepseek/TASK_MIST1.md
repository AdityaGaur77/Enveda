# Task: GO/NO-GO for "MIST rank-1-only promotion" (your reopen.md idea #3)
In `analysis/deepseek/reopen.md` you proposed `a511-nist-mist1`: promote the top-5 candidate with the best MIST
log-likelihood to rank 1 only when it beats the leader by a margin; lock ranks 2-25.
Run the cheap check you described: re-score `analysis/frigid/mist_rerank.py` outputs (or its saved rows under
work/) with a rank-1-only rule, on the timsTOF leak-free holdout. Sweep the margin (e.g. 0.5, 1, 2, 3 nats and
z-units). For each margin report: promotions per 100 molecules, precision (new rank 1 right), harm (old rank 1
was right), and dMRR with a bootstrap CI clustered on molecule. GO only if some margin gives >= 2 promotions per
100 and dMRR CI above 0, with precision well above harm.
Also say what the notebook cell would need at run time (which model files / datasets, GPU or CPU, minutes).
Write `analysis/deepseek/mist1.md`.
Rules: create files only under `analysis/deepseek/`. No Kaggle, no web, no push/submit. Reply with a 10-line summary.
