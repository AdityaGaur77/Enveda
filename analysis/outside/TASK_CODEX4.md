# TASK_CODEX4 — does CE-FPS add on top of the REAL pipeline?
First read C:/Users/adity/.claude/skills/antialgorithm/SKILL.md and follow it. Then read analysis/outside/codex_iso3.md.
Claude's check of codex_iso3 (2026-12-06):
- run_bench.py's rank_metrics breaks ties in the truth's favour. With tie-averaged reciprocal rank, CE-FPS alone is test
  MRR 0.278 (not 0.485); neural 0.245. Fix this in every new number (tie-averaged RR).
- bench_npc has shortcuts: candidate "centroid" (mean Morgan Tanimoto to the other candidates) test MRR 0.418 and
  popularity 0.432; centroid+pop+neural = 0.5825. CE-FPS STILL adds on top: +0.0339 [+0.017, +0.052] on the md5 test half
  (weight 0.75 frozen on fit). So the signal is real on this bench.
Now:
1. Test CE-FPS on top of the real pipeline's top-25: work/out_v69-fair{0,1,2}/rank_rows.parquet (shipped order =
   final_rank; engine-1 rows in eng1_rows.parquet). Query spectra: find them (work/msgpt/sim{k}_test.parquet holds 119/234;
   search work/ and kaggle/v69-fair0 for the rest). Engine-1 is clean for these 234; do not use gl/ice columns as signals.
   Arm: within each molecule's top 25, score = z(-final_rank or fused_score) + w*z(CE-FPS), w frozen on md5 fit half.
   Report rank-1 wins/losses, dMRR@25 tie-averaged, 95% bootstrap CI on the test half.
2. Ablation: coverage-only vs path-only part of CE-FPS, and the single-CE vs multi-CE query split (path credit needs CE).
3. Runtime: CPU seconds per molecule for 25 candidates (Kaggle has 4 CPUs; p524 has about 1 h of slack).
4. Write analysis/outside/codex_iso4.md (<= 600 words): GO only if the test-half CI is above 0 on the real pipeline.
Rules: no edits to kaggle/ or HANDOFF.md; no Kaggle pushes or submits. Line 1 = PENDING while working.
