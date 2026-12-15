# TASK_CODEX5 — chemistry diagnostic-ion rules for same-formula position isomers
First read C:/Users/adity/.claude/skills/antialgorithm/SKILL.md and follow it (start the report with "Defaults rejected").
Then read analysis/deepseek/an_iso75.md (anatomy of the 75 hard misses) and analysis/outside/codex_iso4.md.
Facts:
- 71/75 hard misses have the SAME formula as the wrong rank-1. In 34/34 pairs with spectra, the truth and the impostor
  explain the SAME number of peaks at subformula level. Your CE-FPS (one-bond cuts) added 0 on the real pipeline.
- Types: substituent / ring-atom position moves 32, ring-system changes 22, sugar attachment/identity 11.
  Pairs + SMILES: analysis/deepseek/work/iso75_final.csv, iso75_pairs.parquet. Query spectra: analysis/outside/rebuilt_queries
  and work/msgpt/sim{k}_test.parquet. Real-pipeline harness: analysis/outside/codex4_eval.py.
Idea (different in kind from generic bond cuts): published, class-specific diagnostic ions that one-bond cuts CANNOT make:
  retro-Diels-Alder ring cleavage of flavonoids (1,3A+/1,3B+ ions locate substituents on ring A vs B), ortho-effect losses
  (H2O/MeOH loss only when OH/OMe is ortho to a carbonyl or another OH), radical aglycone [Y0-H]- / Y0+• for 3-O vs 7-O
  glycosides, caffeoyl/feruloyl-quinic acid position rules (Clifford hierarchy: m/z 191/179/173 ratios), glucuronide vs
  glucoside, C- vs O-glycoside 0,2X / 0,3X cross-ring losses (-120/-90).
Steps:
1. Count how many of the 75 (and of bench_npc rank-1 errors, work/r1bench/bench_npc.json) fall in a class one of these rules
   covers. If < 10 of 75, stop and write NO-GO with the counts.
2. Implement the rules in RDKit SMARTS + a predicted-ion list per candidate (analysis/outside/codex5/). CPU only.
3. Score: rule hits weighted by sqrt(intensity), tie-averaged RR. Judge on the real pipeline top-25 exactly like codex_iso4
   (w frozen on md5 fit half, test-half bootstrap CI, rank-1 wins/losses). Report per rule which ones fire and win.
4. Write analysis/outside/codex_iso5.md (<= 600 words). GO only if the test-half CI is above 0 on the real pipeline.
Rules: no edits to kaggle/ or HANDOFF.md; no Kaggle pushes or submits. Line 1 = PENDING while working.
