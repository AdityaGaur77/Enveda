# TASK_ANALOGAUDIT — adversarial audit of analog.md (claimed +0.088, 5.8x anything before)
Your job is to try to BREAK the result in analysis/deepseek/analog.md (scripts analog_*.py, work/analog_*). Check:
1. Leaks the author did not test: same compound under a different key (salts/counter-ions, charges, isotope labels,
   tautomers RDKit does not merge, stereo variants of the metric key = tautomer-canonical stereo-stripped InChIKey-14,
   multi-component SMILES). Recompute the metric key exactly as the competition metric does for truth vs each neighbour.
2. Selection bias: the 100 bench truths are train.parquet library members with their own spectra removed. Are their
   neighbours in the SAME source/ingest_lib batch (series bought together)? Compare the analog-density (nearest distinct
   analogue Tanimoto, top-1 modified cosine) of bench queries vs data/test.parquet queries (analog_testq.*) and vs
   train molecules whose ingest_lib looks like the hidden set (timsTOF, Enveda). Is the hidden set likely as analog-rich?
3. The deployed variant: notebook functions use consensus library ([M+H]+/[M-H]- only, 8 merged rows) and cos^4 weights.
   Re-measure the bench with those exact choices. Does the gain hold?
4. Is the existing N-1c network in kaggle/p514-kz already doing this for the main list? Then what is truly new is only the
   deep tier — measure only that.
Verdict first: CONFIRMED / WEAKENED (new number) / BROKEN. Rules: write only under analysis/deepseek/. No Kaggle, no web,
no push, no submit. Write analysis/deepseek/analog_audit.md.
