# TASK_CODEX7 — tautomer-variant rescoring (idea 3 in analysis/deepseek/ideas2_glm.md)
First read C:/Users/adity/.claude/skills/antialgorithm/SKILL.md and follow it (start the report with "Defaults rejected").
The metric canonicalises tautomers, but the neural scorers see one arbitrary tautomer form per candidate. If the scorer's
output depends on the drawn form, a candidate drawn in an unlucky form loses points it should not lose.
1. Find a neural spectrum->structure scorer that runs locally on CPU (look in work/r1bench/ for how scores_neural_*.json were
   made; sanpier/casmi-spectrum-model-v1 copies under work/ or kaggle/). Say which one you use.
2. Measure first: for candidates of work/out_v69-fair{0,1,2} top-5, enumerate up to 5 RDKit tautomers each and rescore. How much
   does the score vary across tautomers of one candidate, compared with the gap between rank 1 and rank 2? If the variation is
   tiny, stop with NO-GO.
3. If not tiny: score = max over tautomers. Same judge as codex_iso4 (z(-final_rank)+w*z(score), w frozen on md5 fit half,
   test-half tie-averaged dMRR@25, bootstrap CI, rank-1 W/L). Also on work/r1bench/bench_npc.json vs its own shortcuts.
4. Write analysis/outside/codex_iso7.md (<= 500 words). GO only if test-half CI > 0.
Rules: no edits to kaggle/ or HANDOFF.md; no Kaggle pushes or submits. Line 1 = PENDING while working.
