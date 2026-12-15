# Big idea job C: combine different public pipelines
Read `analysis/deepseek/TASK_BIG_COMMON.md` first.
Many public lines score 0.50-0.51 with different add-ons (see `ref_notebooks/`, `ref_notebooks/new1130/`,
`analysis/deepseek/diff511_report.md`, `diff1130_report.md`). If their rank-1 errors differ, a vote between
2-3 different lines run in one notebook could beat each. Questions: which lines are truly different (not the
same frozen bundle; check FROZEN_B64 hashes and stage lists), could 2 of them run within 9 h on a T4, and what
fusion rule (rank-1 agreement vote, reciprocal-rank fusion) would they use? Look for any earlier voting analysis
in HANDOFF.md and analysis/ (search: vote, fusion, rank1_vote). Estimate the gain from how often the lines
disagree at rank 1 on the visible test lists if any saved outputs exist (`ref_notebooks/**/submission*.csv`).
Write `analysis/deepseek/big_fusion.md`.
