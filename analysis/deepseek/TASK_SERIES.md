# TASK_SERIES — set-level scaffold consensus across the 400 hidden molecules
formula.md / absent.md: the truth sits among ~5,000 same-formula isomers at median rank 622 (tier) — only better sorting helps.
Idea: hidden test molecules likely come in compound series (same plant / vendor library). Spectra of series members are
related (shared fragments, modified-cosine edges). Build a test-set graph (modified cosine between the 400 molecules' spectra),
and for each molecule boost tier candidates whose Murcko/generic scaffold matches the confident top-1 scaffolds of its
graph neighbours. The N-1c neighbour network in kz (cell ~17) does something near this for the MAIN list; check exactly what it
does and whether it ever touches the deep PubChem tier. Measure on the leak-free v66 SIM (work/out_v66-sim*, whole SIM is clean)
or the big_depth bench: truth tier rank, recall@5, MRR via the 5-slot merge, CI.
Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first; NO-GO is fine.
If GO: exact patch for kaggle/p514-kz/casmi26-p514-kz.ipynb (old once, compiles, < 1,048,576 bytes). Write analysis/deepseek/series.md.
