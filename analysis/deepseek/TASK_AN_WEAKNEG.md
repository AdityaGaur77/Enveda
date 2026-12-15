# TASK_AN_WEAKNEG — does the "weak group" rule hold in negative mode?
Context: p524's STRAT cell (analysis/outside/p524_decoded/cell_42.py, cell_44.py) defines a weak group: no library match
>= 0.825, positive mode only. Board probes said: in that group the answer is at rank 1 or missing (ranks 2-25 hold ~0.001
of the score), while elsewhere rank 2 holds ~1/10. STRAT gives that group an earlier list (late rerank stages undone): +0.003.
We pushed p524sn (same rule incl. negative mode) and p524st (lib_tau 0.90). Give offline evidence for or against.
1. On work/r1bench/bench_npc.json (primary) and work/out_v69-fair{0,1,2}/rank_rows.parquet (secondary), split molecules by
   ionization mode x library_max bucket (<0.825, 0.825-0.90, >=0.90) where those columns exist (find them; say if missing).
2. For each cell: share of MRR from rank 1, from ranks 2-5, from 6-25, and share with no truth in top 25. Bootstrap CIs.
3. Say whether negative-mode / 0.825-0.90 molecules look like the weak group (rank 2-25 share ~0) or not.
4. Write analysis/deepseek/an_weakneg.md (<= 400 words). Line 1 = PENDING while working; then SUPPORTS / AGAINST / UNCLEAR.
Rules: write only under analysis/deepseek/; never edit kaggle/ or HANDOFF.md; never push or submit to Kaggle.
ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.
