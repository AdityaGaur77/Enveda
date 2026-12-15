# TASK_ARMS — mine the "78 arms" notebook for untried wins
Read ref_notebooks/p514/casmi26-0-514-what-moved-the-board-78-arms (all cells, outputs too).
Do:
1. List every arm with its reported board score and the exact change.
2. Mark arms we already ran (see HANDOFF.md scores and analysis/deepseek/p514_diff.md) and arms nobody ran.
3. Pick up to 3 untried arms that could add >= +0.002 on the 0.514 base kaggle/p514-kz. For each: exact old/new string
   (old occurs once in kaggle/p514-kz/casmi26-p514-kz.ipynb), why, risk.
Write: analysis/deepseek/arms.md (verdict first). Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit.
