# TASK_AN_SLOTS — give analog more slots when it is confident
The shipped analog cell inserts 5 tier rows at fixed output ranks 2,4,6,8,10. Idea: dynamic slots — when the analogue vote is
confident (big score gap, many agreeing anchors, top-1 neighbour cosine high), allow rank 1 or more slots; when weak, fewer.
Measure on a bench that has BOTH the real final list and the tier (v66 SIM + analog bench; strongbase.md/analog.md methods):
rank-1 fixes vs breaks, MRR, CI, warm and cold. Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first; NO-GO is fine. Leak-free evidence only (exclude the query's own InChIKey-14 under the competition metric key; report the cold scenario too, see an_cold.md). If GO: a patched notebook built from kaggle/p514-analog/casmi26-p514-analog.ipynb (old once, compiles, < 1,048,576 bytes, fail-closed) saved under analysis/deepseek/ with a short name. Write analysis/deepseek/an_slots.md.
