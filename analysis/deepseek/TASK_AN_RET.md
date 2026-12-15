# TASK_AN_RET — better anchors: combine spectral similarity measures for analog retrieval
Analog voting (kaggle/p514-analog) picks the 5 nearest library spectra by modified cosine only (library_raw_edges, tau 0.6).
Idea: anchor quality drives the gain (an_cold.md: harmful votes are high-cosine isomers). Re-rank the top-100 retrieved library
neighbours by a combination of modified cosine, spectral entropy similarity, and neutral-loss cosine (and peak-count overlap),
then take the top 5. Measure on the analog bench (analog_deployed*.py, deployed choices) warm and cold: mrr5, gain, CI, and the
time cost. Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first; NO-GO is fine.
If GO: patched notebook from kaggle/p514-analog/casmi26-p514-analog.ipynb (compiles, < 1,048,576 bytes, fail-closed) saved as
analysis/deepseek/casmi26-p514-anret.ipynb. Write analysis/deepseek/an_ret.md.
