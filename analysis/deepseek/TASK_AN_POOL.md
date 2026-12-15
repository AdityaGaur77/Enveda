# TASK_AN_POOL — analog voting in the other channels (pool / COCONUT and VT), not only the PubChem tier
kaggle/p514-analog applies analogue voting (5 nearest library spectra, cos^4 * Tanimoto) to the PubChem +-10 ppm tier only.
The pipeline has other candidate channels: the pool (COCONUT + train structures) window before its cut, and the VT virtual tier
(kz cell 27). absent.md: many truths are in the POOL but ranked low. Measure on a leak-free bench (analog_deployed*.py method;
v66 SIM for the pool) whether analogue voting over the pool window and the VT rows finds truths the current order misses, and
how many of those are NOT already caught by the tier version. Rules: write only under analysis/deepseek/. No Kaggle, no web,
no push, no submit. Verdict first; NO-GO is fine. If GO: patched notebook built from kaggle/p514-analog/casmi26-p514-analog.ipynb
(old once, compiles, < 1,048,576 bytes, fail-closed) saved under analysis/deepseek/. Write analysis/deepseek/an_pool.md.
