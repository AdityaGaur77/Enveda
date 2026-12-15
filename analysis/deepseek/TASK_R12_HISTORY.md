# TASK R12_HISTORY — what kinds of changes ever raised our board score?
Rules: write only under analysis/deepseek/. Never touch kaggle/ or HANDOFF.md. No push/submit.
Read SKILL_RULE.txt. Report analysis/deepseek/r12_history.md, first line: the 3 change types with the best board record.
Data: `kaggle competitions submissions enveda-CASMI26-molecule-id-mass-spectra --csv` (all our submissions, with descriptions and
public scores; set PYTHONUTF8=1), EXPERIMENTS.md, HANDOFF.md (read only), MORNING_*.md.
1. Build a table: submission, base it was built on, the one change, public score, delta vs its base. Save as work/r12_history.csv.
2. Group the changes into types (copy of a public notebook, rank-1 swap/lock, rank 2-5 insert, tail insert, new candidate source,
   reweight/fusion lambda, stage off, popularity/prior, other). Per type: n, wins (>base), ties, losses, mean delta.
3. Same for the public notebooks' version tables in ref_notebooks/ (other authors' probes on the same base).
4. Say which change types are worth the 5 slots/day left until 12-14, and which are dead. Note the public LB has ~125 molecules:
   one rank-1 flip ~ 0.004, so deltas of 0.001-0.002 are noise.
