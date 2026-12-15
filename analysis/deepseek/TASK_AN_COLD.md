# TASK_AN_COLD — how much does analog keep if the hidden set is NOT from the same batches?
analog_audit.md: 92 % of bench neighbours come from the query's own enveda-180 batch. Re-measure the deployed arm
(analog_deployed*.py) with the library EXCLUDING the query's own ingest_lib / batch (and, separately, all enveda-180 rows).
Report the gain in each scenario, so we know the floor. Also: is there a cheap gate (top-1 neighbour cosine, number of
anchors) that keeps the gain and avoids harm when the library is cold? Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first; NO-GO is fine. Leak-free evidence only (exclude the query's own InChIKey-14 under the competition metric key). If GO: a patched notebook built from kaggle/p514-analog/casmi26-p514-analog.ipynb (the shipped analog test; old once, compiles, < 1,048,576 bytes, fail-closed) saved under analysis/deepseek/. Write analysis/deepseek/an_cold.md.
