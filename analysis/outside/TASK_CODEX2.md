# TASK_CODEX2 — is "parent-spectrum support" real, or library leak?
First read C:/Users/adity/.claude/skills/antialgorithm/SKILL.md and follow it. Then read analysis/outside/codex_ideas1.md.
Claude reran your parent-spectrum-support swap (f_derivation__dp_best_sim_nz of rank 2 > rank 1 -> swap ranks 1 and 2)
on ALL 234 v69-fair molecules. Engine-1 (FPNet A + newranker_npfree) never saw these identities, so the MSG filter is not
needed for engine-1 features. Result: all 36 fired, W25 L4, +0.045 [+0.024,+0.066]; md5 test half W13 L1, +0.047.
The risk: the feature comes from ext/ahmedberatozer__casmi26-v4b-models/code/fe_v4/fams/derivation.py: a candidate is
derived by one transform from a library analog ("parent") whose spectrum is close to the query. analysis/deepseek/an_mix.md
showed the hidden test has no close library relatives: analog voting won +0.046 offline and TIED on the board; only the
"colder" library (no enveda-180, no pluskal_ms2 rows) matched the board.
Do:
1. Find which library the v69-fair analogs/parents come from (v.an_sid / parent_sid; grep the v69 notebook kaggle/v69-fair0 and work/).
2. For each fired molecule, find the parent's library (ingest_lib in data/train.parquet) and its Tanimoto to the truth.
   Report W/L when parents from enveda-180 and pluskal_ms2 are removed (colder), and when parents with Tanimoto >= 0.7 to
   the truth are removed. If you can recompute dp_best_sim_nz on the colder library, do it; else drop those supports.
3. Check if p524 (kaggle/p524/casmi26-p524.ipynb, the V66AG pipeline) computes this feature or anything like it (grep
   derivation / dp_best_sim / an_sid). Say exactly what a p524 cell would need to compute it, and GPU/CPU minutes.
4. Write analysis/outside/codex_swap2.md (<= 600 words): table of W/L/dMRR/CI per library setting, verdict GO/NO-GO.
Rules: do not edit kaggle/, HANDOFF.md or existing files. No Kaggle pushes or submits. Line 1 = PENDING while working.
