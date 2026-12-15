# TASK_ANALOG — analog voting to sort the deep PubChem tier (MS2Query-style)
absent.md: truth at median rank 622 of ~14k same-mass tier rows. Idea: for each query spectrum, find the k nearest library
spectra in data/train.parquet (cosine / modified cosine, ANY mass, group-excluded by the query's own InChIKey-14), take their
structures, and score each tier candidate by similarity-weighted max/mean Tanimoto to those analog structures. Analogs share
substructures with the truth even when the truth itself is not in the library. Then fuse with the current tier score.
HANDOFF.md says cross-mass PARENT retrieval for graft was weak (sanpier two-tower 12%) — that was a different use (generation).
Check that, and parent512 (work/parent512/), and say what differs. Measure on the leak-free big_depth bench / v66 SIM: truth tier
rank, recall@5, MRR via the 5-slot merge, CI.
Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first; NO-GO is fine.
If GO: exact patch for kaggle/p514-kz/casmi26-p514-kz.ipynb (old once, compiles, < 1,048,576 bytes). Write analysis/deepseek/analog.md.
