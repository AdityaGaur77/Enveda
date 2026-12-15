# TASK_CODEX6 — peak-dropout stability (your idea 4 from ideas2_codex.md)
First read C:/Users/adity/.claude/skills/antialgorithm/SKILL.md and follow it (start the report with "Defaults rejected").
Test your idea 4: a same-formula rank-1 call that rests on one coincident peak should not beat a call that survives losing it.
1. Use a CPU scorer that takes the spectrum as input and that is NOT memorised on these truths: engine-1 (FPNet A +
   newranker_npfree; find how v69-fair computed eng1_rows.parquet, under kaggle/v69-fair0 or analysis/) or, if that cannot run
   on CPU, CE-FPS coverage (analysis/outside/codex3/cascade_discriminator.py). Say which.
2. For each molecule of work/out_v69-fair{0,1,2} with spectra (analysis/outside/rebuilt_queries), re-score the shipped top-5
   after masking each of the 3 strongest peaks in turn. Stability = worst-case rank of the candidate across masks.
3. Preregister ONE rule on the md5 fit half (e.g. swap rank 1 and 2 when rank 1 is unstable and rank 2 is stable), freeze,
   report test half: tie-averaged dMRR@25, bootstrap CI, W/L. Also report: are fires enriched for rank-2 truths?
4. Write analysis/outside/codex_iso6.md (<= 500 words). GO only if the test-half CI > 0.
Rules: no edits to kaggle/ or HANDOFF.md; no Kaggle pushes or submits. Line 1 = PENDING while working.
