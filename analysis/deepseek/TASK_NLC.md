# TASK_NLC — the NLC stage from the Family B notebooks
Context: p514_diff.md. exp365/367/369 (ref_notebooks/p514/) add an NLC stage plus a rank-1 lock and higher lambdas.
Do:
1. Explain NLC in 10 lines: inputs, what it changes, which cell.
2. Measure NLC ALONE (rank 1 NOT locked, kz lambdas [0.5,0.5]) on the bench in p514_bench5.py,
   using ONLY molecules whose truth is NOT in MassSpecGym (ext/massspecgym/MassSpecGym.tsv, any fold).
3. Give the exact one-change patch (old/new strings, old occurs once) to add NLC to kaggle/p514-kz/casmi26-p514-kz.ipynb.
Write: analysis/deepseek/nlc.md (verdict GO/NO-GO first). Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit.
