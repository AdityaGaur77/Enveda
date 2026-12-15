# TASK_MASSCAL — mass recalibration to shrink the candidate window
Facts: 99% of Enveda spectra within 6.6 ppm, median +1.5 ppm (HANDOFF.md ~978). A plain 8.5 ppm window hurt (-0.010).
Idea: correct the systematic shift (global or per-molecule from fragment peaks with known formulas), then rank candidates
with a ppm-error likelihood term (Gaussian on corrected error) instead of a hard window. Fewer decoys in big windows.
Measure on train.parquet Enveda/timsTOF rows: ppm error distribution of truth vs decoys after correction, and the
MRR change on a leak-free bench when adding the likelihood term.
Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first; NO-GO is fine. First grep HANDOFF.md to make sure the idea is not already closed; if it is, say so and stop. Evidence must be leak-free (truth not in MassSpecGym train fold if GLACIER/ICEBERG used; no NIST). If GO: exact patch for kaggle/p514-kz/casmi26-p514-kz.ipynb (old/new, old once, compiles, < 1,048,576 bytes). Write analysis/deepseek/masscal.md.
