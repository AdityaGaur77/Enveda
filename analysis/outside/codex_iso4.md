NO-GO

CE-FPS does not add measurable value on the real v69 pipeline when the shipped order is the base. I evaluated 5,826 candidates (the first 25 shipped by `final_rank`) for all 234 molecules. The six query panels were reconstructed from the saved simulation truth tables and `data/train.parquet`; the reconstruction is exact for the supplied sim0–sim2 panels. Four truths are outside the shipped top-25 and therefore score zero under both arms.

Primary arm: within each molecule, `z(-final_rank) + w*z(CE-FPS)`, with `w` selected only on the md5 fit half (107 fit, 127 test). Tie-averaged MRR@25 selected `w=0.00` (the numerical value was 1.8e-15). Test MRR@25 is 0.6423 for both base and fused, ΔMRR = 0.0000, bootstrap 95% CI [0.0000, 0.0000]. There are 0 unique rank-1 wins and 0 losses. GLACIER and ICEBERG columns were not used; engine-1 rows were used only as the clean candidate provenance check.

The permitted `fused_score` base is a sensitivity check, not the primary verdict. It selects `w=0.60`, gives 6 wins and 3 losses, and ΔMRR = +0.0060, but the 95% CI is [-0.0226, +0.0350], so it also fails the GO rule.

Ablation on the `fused_score` sensitivity arm: coverage-only selects `w=0.50`, ΔMRR = +0.0095 [−0.0134, +0.0348]; path-only selects `w=0.40`, ΔMRR = −0.0060 [−0.0153, +0.0027]. Standalone tie-averaged MRR@25 over all 234 is 0.2006 for full CE-FPS, 0.2155 for coverage-only, and 0.1590 for path-only. On the fused-score arm, full CE-FPS changes ΔMRR by +0.0027 [−0.0284, +0.0351] on 109 multi-CE test queries and +0.0257 [−0.0205, +0.0931] on 18 single-CE queries; path-only is 0.0000 on single-CE and −0.0070 [−0.0176, +0.0033] on multi-CE.

Runtime was 815.4 aggregate CPU seconds, or 3.48 CPU seconds per molecule for 25 candidates (median 3.35, p90 6.20), using four workers. Four-worker wall time was 211.6 seconds total (0.90 seconds per molecule throughput). No Kaggle files or `HANDOFF.md` were edited.
