# TASK_CODEX8 — which offline judge predicts the board?
First read C:/Users/adity/.claude/skills/antialgorithm/SKILL.md and follow it (start the report with "Defaults rejected").
Fact: p524pop (promote a more-popular same-formula isomer at ranks 2-5) scored 0.460 vs p524 0.524 on the board.
The leak-free judge work/out_v69-fair{0,1,2} said +0.21; the clean bench work/r1bench/bench_npc.json said -0.08.
1. From HANDOFF.md, analysis/deepseek/*.md and analysis/outside/*.md, collect every change that has BOTH a board result
   (LB delta vs its base) and an offline number on the judge and/or bench_npc. Make a table: change, board delta, judge delta,
   bench delta. Write it to analysis/outside/codex8/table.csv.
2. Count sign agreement for each offline judge. Which one predicts the board? Is the miss linked to popularity rules?
3. Find WHY the judge favours popularity: compare the popularity of truths in the judge, in bench_npc, and of p524 rank-1
   on the public test (pool_popularity.csv via the frozen candidate files under work/ if present). Say what subset of the judge
   (if any) behaves like the board.
4. Write analysis/outside/codex_iso8.md (<= 500 words): the table summary, the trusted judge, one rule for future tests.
Rules: no edits to kaggle/ or HANDOFF.md; no Kaggle pushes or submits. Line 1 = PENDING while working.
