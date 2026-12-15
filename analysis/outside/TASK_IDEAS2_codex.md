# IDEAS2 — new, untried ideas to raise the CASMI26 score (you are agent: codex)
First read C:/Users/adity/.claude/skills/antialgorithm/SKILL.md and follow it (you have no skill loader; read the file).
Goal: invent ideas we have NOT tried that can move 3+ public-board molecules to rank 1. Our best is 0.521; gold is now about
0.540 (+0.019, about 5 molecules on the 125-molecule public board). Deadline 2026-12-14.
Read first (short): analysis/OUTSIDE_BRIEF.md, the first block of HANDOFF.md ("Research closed" lines), analysis/deepseek/an_iso75.md
(Verdict + Types), analysis/deepseek/an_gold.md (Verdict). Skim the file names in analysis/deepseek/ (TASK_*.md, an_*.md, big_*.md)
so you do not repeat a closed idea.
Facts that matter:
- 96% of judged loss is truths at ranks 2-25; 71/75 hard misses are SAME-formula isomers that explain the SAME peaks.
- About 40-45% of hidden truths are in no candidate list at all.
- Rank-1 swap/gate rules and library/analog rules that win offline transfer to the board at about 2%. Hidden molecules
  have no close library relatives. GLACIER/ICEBERG scores are memorised on most offline molecules (do not trust them offline).
- Closed this week too: GLACIER swap, gate on GL rerank, parent-spectrum swap, CE-FPS one-bond fragment cuts, key/duplicate
  bookkeeping, ICE/GL fusion lambdas. Running now (do not duplicate): diagnostic-ion chemistry rules, two-bond ring cuts,
  popularity of isomers, literature scan.
Method:
1. Roll a seed: python C:/Users/adity/.claude/skills/antialgorithm/scripts/seed.py idea  (use py or python3 if needed).
   Use it as the starting point and tie it to this problem with a reason.
2. Write 6 ideas that differ in KIND from each other and from the closed list. For each: mechanism in 2 sentences, why it
   could transfer to the board (not only offline), the cheapest falsification test on files in this repo (judge:
   work/out_v69-fair{0,1,2}/rank_rows.parquet real pipeline top-25, 234 molecules, md5 fit/test halves, tie-averaged MRR;
   or work/r1bench/bench_npc.json), and effort in hours.
3. Pick the best one and RUN its cheapest falsification test (CPU only, code under analysis/deepseek/ideas2/codex/).
4. Write analysis/outside/ideas2_codex.md (<= 700 words): Defaults rejected, the 6 ideas table, the test result.
   Line 1 = PENDING while working.
No edits to kaggle/ or HANDOFF.md. No pushes, no submits, no Kaggle account.

ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.
