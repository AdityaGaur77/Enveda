# TASK_AN_TIME — will the analog cell finish on the hidden rerun?
kaggle/p514-analog/casmi26-p514-analog.ipynb last cell (_analog_overlay). Local smoke: 3 molecules 236 s (mostly library build).
The hidden rerun has ~400 molecules (~900 spectra) and the cell runs AFTER the whole pipeline (which uses 3-5 h of the 9 h GPU
session; the cell's own budget comes from NB_T0). Estimate, by timing the cell's parts locally on 50 and 100 visible molecules
(scale up): library build, edges, per-window Morgan fingerprints (median 14k rows x 400), total. Does it fit the budget the cell
computes? If not, which cheap change makes it fit (fingerprint cache per unique tier key, fewer workers, kmax)? Is the
fail-closed path correct (on timeout, submission.csv byte-identical)? Rules: write only under analysis/deepseek/. No Kaggle,
no web, no push, no submit. Verdict first (FITS / AT RISK / DOES NOT FIT). If a fix is needed: patched notebook under
analysis/deepseek/. Write analysis/deepseek/an_time.md.
