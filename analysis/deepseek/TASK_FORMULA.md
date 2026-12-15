# TASK_FORMULA — shrink the deep PubChem tier by predicted formula
absent.md: truths sit at median rank 622 of a median 14,034-row +-10 ppm tier; 5 slots. A +-10 ppm window holds MANY formulas.
Idea: predict the molecular formula from the MS/MS (fragment subformula explanation score per candidate formula, as SIRIUS
does; analysis/msgpt has subformulae code), then rank the tier only within the top-1/top-3 predicted formulas.
Measure on the big_depth bench (work/big_depth*.json, leak-free): truth formula top-1/top-3 accuracy of the predictor; truth
rank inside the restricted tier vs 622; expected MRR via the 5-slot merge. Grep HANDOFF.md first (p28formula, adduct1) and say
what differs from those.
Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first; NO-GO is fine.
If GO: exact patch for kaggle/p514-kz/casmi26-p514-kz.ipynb (old once, compiles, < 1,048,576 bytes). Write analysis/deepseek/formula.md.
