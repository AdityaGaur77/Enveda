# TASK_AN_VAR — analog variants (author session)
The analog cell is shipped as kaggle/p514-analog (cos^4, kmax 5, positions 2,4,6,8,10, analogue-only order). Measure on the
same bench (analog_deployed*.py): (a) fused with tier z at lambda 0.5/0.75/1.0 (analog.md said +0.008); (b) linear cos vs cos^4;
(c) kmax 3/5/8 and positions (1,2,4,6,8 = allow rank 1? only if rank-1 truth rate justifies; 2,3,4,5,6); (d) adding
[M+Na]+ library entries. Give the single best variant and its patch. Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first; NO-GO is fine. Leak-free evidence only (exclude the query's own InChIKey-14 under the competition metric key). If GO: a patched notebook built from kaggle/p514-analog/casmi26-p514-analog.ipynb (the shipped analog test; old once, compiles, < 1,048,576 bytes, fail-closed) saved under analysis/deepseek/. Write analysis/deepseek/an_var.md.
