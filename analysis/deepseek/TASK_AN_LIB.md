# TASK_AN_LIB — bigger analogue library
Analog voting finds the 5 nearest library spectra. The notebook library is data/train.parquet only. Attached datasets include
taeyangg4/casmi26-extlib-gnps-full and samartalwar/casmi-2026-spectral-library-massbankharmonized (check ext/ and HANDOFF.md
for local copies; NO NIST-derived rows - host rule). Measure whether adding them to the analogue library raises the deployed gain,
especially in the cold scenario (exclude the query's own batch). Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first; NO-GO is fine. Leak-free evidence only (exclude the query's own InChIKey-14 under the competition metric key). If GO: a patched notebook built from kaggle/p514-analog/casmi26-p514-analog.ipynb (the shipped analog test; old once, compiles, < 1,048,576 bytes, fail-closed) saved under analysis/deepseek/. Write analysis/deepseek/an_lib.md.
