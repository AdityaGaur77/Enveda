# TASK_TTA — test-time augmentation of the first-stage scorer
Idea: 40% of truths never reach the top 25 because they lose in big same-mass windows at the FIRST stage (budget.md).
Average the neural/fingerprint scorer over several views of each query spectrum (peak dropout, sqrt vs linear intensity,
top-k peaks only, precursor peak removed, +-1.5 ppm m/z jitter). Ensembles of views often lift recall of the right isomer.
Measure recall@25 and MRR on the leak-free sim/bench (analysis/r1bench, memory casmi26-clean-sim-source) for 1 view vs 4-8 views.
Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first; NO-GO is fine. First grep HANDOFF.md to make sure the idea is not already closed; if it is, say so and stop. Evidence must be leak-free (truth not in MassSpecGym train fold if GLACIER/ICEBERG used; no NIST). If GO: exact patch for kaggle/p514-kz/casmi26-p514-kz.ipynb (old/new, old once, compiles, < 1,048,576 bytes). Write analysis/deepseek/tta.md.
