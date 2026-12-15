# TASK_CODEX9 — anti-popularity: demote a popular rank 1 when spectra disagree
First read C:/Users/adity/.claude/skills/antialgorithm/SKILL.md and follow it (start the report with "Defaults rejected").
Fact: promoting more-popular same-formula isomers lost 0.064 on the board (p524pop 0.460 vs p524 0.524). So the board's truths
are often NOT the popular isomer. The base pipeline still has popularity in its ranking (DocPrior POP_W, formula-consensus
overlay with docs weight ~47%, see analysis/outside/p524_decoded/cell_14.py, cell_38.py).
1. Primary judge = work/r1bench/bench_npc.json (it predicted the board sign; the v69-fair judge did not). Secondary = the
   v69-fair judge (report it, do not decide on it).
2. Rule family: if rank 1 is much more popular (pool_popularity.csv) than a same-formula candidate at ranks 2-5 AND the
   spectral evidence without popularity (neural / ICE / GL / fused score without the pop term) prefers that candidate, swap.
   Freeze thresholds on an md5 fit half; report test half: dMRR@25 tie-averaged, bootstrap CI, rank-1 W/L, fires.
3. Also test the mild form: subtract a small popularity term from the base score (pop down-weight), same protocol.
4. Write analysis/outside/codex_iso9.md (<= 500 words). GO only if the bench test-half CI > 0.
Rules: no edits to kaggle/ or HANDOFF.md; no Kaggle pushes or submits. Line 1 = PENDING while working.
