# TASK_AN_MAIN — analog voting for the main list (ranks 1-5), not just the deep tier
budget.md: ranks 2-5 hold 8.5 % of truths (+0.048 pot). The frozen N-1c network (kz cell 17, _NNET, lambda 0.35, cos^4 * Tanimoto
over K=5 library edges) already reranks the 25 listed candidates. On a leak-free bench with the real 0.51x lists (work/out_v66-sim*,
strongbase.md shows how to replay), measure: N-1c lambda 0.35 vs 0.5/0.75/1.0; analog score (deployed retrieval) as an extra
rerank term for ranks 1-5. Only claim GO if CI excludes 0. Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first; NO-GO is fine. Leak-free evidence only (exclude the query's own InChIKey-14 under the competition metric key). If GO: a patched notebook built from kaggle/p514-analog/casmi26-p514-analog.ipynb (the shipped analog test; old once, compiles, < 1,048,576 bytes, fail-closed) saved under analysis/deepseek/. Write analysis/deepseek/an_main.md.
