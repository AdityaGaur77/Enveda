# TASK_TIERENS — better sort of the deep PubChem tier with scorers we already have
absent.md: truth at median rank 622 of ~14k tier rows; the tier channel gets 5 slots. Which scorer orders the PubChem tier in
kaggle/p514-kz (find the cell)? Datasets already attached include several spectrum->structure models (sanpier spectrum model,
dmitriigluzdov fold-safe fpnet, bgunshui scorer-v2, ishankarnick scorer-x1full). On the leak-free big_depth bench
(analysis/deepseek/work/big_depth*.json, absent.md method), measure the truth rank in the tier for each scorer alone and for
rank/z-score ensembles of 2-4 of them. Report median truth rank, recall@5 into the tier slots, MRR via the 5-slot merge, CI.
Grep HANDOFF.md first for closed ensembles (nn480 seeds, MIST, rr8full) and say what differs.
Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first; NO-GO is fine.
If GO: exact patch for kaggle/p514-kz/casmi26-p514-kz.ipynb (old once, compiles, < 1,048,576 bytes). Write analysis/deepseek/tierens.md.
