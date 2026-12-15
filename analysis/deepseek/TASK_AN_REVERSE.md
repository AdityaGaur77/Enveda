# TASK_AN_REVERSE — check our top candidates from the other side
Today the pipeline asks "which candidate matches the query spectrum". Reverse it for ranks 1-5 of the real lists: for each
candidate, find library spectra of ITS close analogues (Tanimoto >= 0.6 to the candidate, not the query's own key), and ask
whether those spectra look like the query (modified cosine). A wrong rank-1 isomer often has close analogues whose spectra do
NOT match. Measure on a bench with real lists (v66 SIM or hardbench, strongbase.md/an_order.md methods): rank-1 fixes vs breaks
if we swap rank 1 and 2 when the reverse score clearly favours rank 2. Before you start, read analysis/deepseek/ANTIALGORITHM.md and apply its rule to every design choice in this job: name the default first, then move away from it using a fact about this project. SMALL JOB: finish within 45 minutes; if time runs short, write what you measured so far. Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit, no NIST. Leak-free (exclude the query's own InChIKey-14 under the metric key; report warm and cold as in an_cold.md). Verdict first; NO-GO is fine. Write analysis/deepseek/an_reverse.md.
