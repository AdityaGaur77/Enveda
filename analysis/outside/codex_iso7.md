Defaults rejected

NO-GO

I used the locally runnable CPU scorer from `sanpier/casmi-spectrum-model-v1`, checkpoint `best_validation_model.pt` (the clean validation checkpoint). For every candidate I scored the drawn SMILES and up to five RDKit tautomers, then used the maximum. The audit covered 234 molecules and 1,170 v69-fair top-five candidates; 3,774 tautomer forms were generated.

Tautomer sensitivity was usually absent: median candidate score range was 0.0000, mean 0.00875, and 41/1,170 candidates were nonzero. The outlier maximum was 2.506. The original scorer rank-1/rank-2 gap had median 0.2009 and mean 0.3158, so the typical variation is small (mean spread/gap 2.8%), but the outliers justified testing max-over-tautomers rather than stopping on the median.

Using the codex_iso4 judge (`z(-final_rank) + w*z(score)`, `w` fit only on the md5 fit half, tie-averaged MRR@25), fit selected `w=0.65` (107 fit molecules). On the frozen 127-molecule test half, base MRR@25 was 0.6349 and max-tautomer MRR@25 was 0.6425: ΔMRR = +0.0076, bootstrap 95% CI [-0.0253, +0.0409], with rank-1 W/L 10/6. The CI crosses zero, so the required GO condition fails.

For `work/r1bench/bench_npc.json`, the existing clean neural scorer reference was MRR/top-1: full score 0.2504/0.1407, cosine shortcut 0.2493/0.1407, fingerprint shortcut 0.1931/0.1181 (1,016 molecules). A full max-tautomer bench_npc rerun was stopped after 100/1,016 because it was impractically slow; it is not needed for the no-go decision.

No Kaggle files or `HANDOFF.md` were edited.
