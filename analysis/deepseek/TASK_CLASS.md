# TASK_CLASS — compound-class prior from the spectrum
Idea: in big same-mass windows, candidates come from many compound classes (terpenoid, flavonoid, alkaloid, peptide...).
Train a light classifier (spectrum -> class) on data/train.parquet (class from SMILES via RDKit rules or scaffold families;
group-split by InChIKey-14), then add log P(class of candidate | spectrum) to the candidate score. Never tried (no CANOPUS /
NPClassifier in HANDOFF.md). Measure on leak-free held-out molecules: recall@25, MRR, rank-1 fix/break.
Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first; NO-GO is fine. First grep HANDOFF.md to make sure the idea is not already closed; if it is, say so and stop. Evidence must be leak-free (truth not in MassSpecGym train fold if GLACIER/ICEBERG used; no NIST). If GO: exact patch for kaggle/p514-kz/casmi26-p514-kz.ipynb (old/new, old once, compiles, < 1,048,576 bytes). Write analysis/deepseek/classprior.md.
