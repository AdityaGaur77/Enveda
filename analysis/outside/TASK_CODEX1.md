# TASK_CODEX1 — new ideas for CASMI26 gold, each with a cheap leak-free test
First read C:/Users/adity/.claude/skills/antialgorithm/SKILL.md and follow it for every idea you make (it is a required skill).
Then read analysis/OUTSIDE_BRIEF.md (the project brief), the first block of HANDOFF.md, analysis/outside/antigravity.md,
analysis/outside/antigravity_check.md and analysis/outside/codex.md (your earlier CERS report). Do not repeat ideas in those
files or in the brief's closed list. Do not propose FOAM or CERS again.

KEY FACT learned today: on our clean sim (work/out_v69-fair{0,1,2}/rank_rows.parquet, 234 mols), 202/234 truths are in
the MassSpecGym train fold (ext/massspecgym/MassSpecGym.tsv), and stock GLACIER/ICEBERG were trained there. So any test that
uses GLACIER/ICEBERG scores must be judged on MSG-train-free molecules only, or it measures memory.

Do this:
1. Write a "Defaults rejected" section (3 ideas most people would try first, and why not here).
2. Make 5 ideas that differ in KIND (signal, decision rule, data source, candidate source, metric bookkeeping...). Each idea:
   mechanism, one fact from this repo that says why it fits HERE, how it would plug into kaggle/p524/casmi26-p524.ipynb
   (which cell), GPU minutes, and a cheap offline test on leak-free data.
3. Run the cheap offline test for your 2 best ideas yourself (python scripts under analysis/outside/codex1/). Report wins vs
   losses on rank 1, dMRR@25 and a molecule-level bootstrap 95% CI, on an md5 fit/test split.
4. Write analysis/outside/codex_ideas1.md (at most 900 words): Defaults rejected, idea table, test results, and the one idea
   you would ship as a GPU test, or "none is solid".
Rules: do not edit kaggle/, HANDOFF.md or existing files. No Kaggle pushes, no submits, no Kaggle account use. No NIST data.
Put the word PENDING on line 1 of codex_ideas1.md while you work.
