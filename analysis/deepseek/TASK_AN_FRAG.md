# TASK_AN_FRAG — analog voting weighted by WHICH peaks are shared
Analog voting (analog.md) scores tier candidates by Tanimoto to the 5 nearest library structures, weighted by cos^4.
Idea: two spectra can share peaks for different reasons. Weight each anchor's vote by the substructures that explain the SHARED
peaks (fragment subformulae / MAGMa-like: substructures of the anchor whose mass matches a shared fragment or neutral loss), and
score candidates by whether they contain those substructures, instead of whole-molecule Tanimoto. Measure on the analog bench
(analog_deployed*.py) warm and cold. Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first; NO-GO is fine. Leak-free evidence only (exclude the query's own InChIKey-14 under the competition metric key; report the cold scenario too, see an_cold.md). If GO: a patched notebook built from kaggle/p514-analog/casmi26-p514-analog.ipynb (old once, compiles, < 1,048,576 bytes, fail-closed) saved under analysis/deepseek/ with a short name. Write analysis/deepseek/an_frag.md.
