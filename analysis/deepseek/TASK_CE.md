# TASK_CE — collision-energy-aware forward-model matching
Idea: ICEBERG/GLACIER in the p514-kz fusion cell may predict at one fixed CE or ignore the query CE. Enveda spectra have
collision_energy_ev. Check what CE the cell passes; if fixed, test matching each query spectrum against a prediction at its
own CE (or a CE-merged prediction vs CE-merged query). Measure on leak-free molecules (not in MassSpecGym train fold).
Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first; NO-GO is fine. First grep HANDOFF.md to make sure the idea is not already closed; if it is, say so and stop. Evidence must be leak-free (truth not in MassSpecGym train fold if GLACIER/ICEBERG used; no NIST). If GO: exact patch for kaggle/p514-kz/casmi26-p514-kz.ipynb (old/new, old once, compiles, < 1,048,576 bytes). Write analysis/deepseek/ce.md.
