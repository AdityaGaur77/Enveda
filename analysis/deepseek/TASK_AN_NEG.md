# TASK_AN_NEG — analog voting for negative-mode-only molecules
About 7 % of molecules are negative-mode only; ICEBERG/GLACIER cannot score them, so they are the weakest group. The analog
library includes [M-H]- consensus spectra. On the analog bench and any leak-free negative-mode molecules, measure the analog
gain for the negative-only subset alone, and whether giving that subset more inserted slots (e.g. 5 slots at 2,3,4,5,6) pays.
Before you start, read analysis/deepseek/ANTIALGORITHM.md and apply its rule to every design choice in this job: name the default first, then move away from it using a fact about this project. SMALL JOB: finish within 45 minutes; if time runs short, write what you measured so far. Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit, no NIST. Leak-free (exclude the query's own InChIKey-14 under the metric key; report warm and cold as in an_cold.md). Verdict first; NO-GO is fine. Write analysis/deepseek/an_neg.md.
