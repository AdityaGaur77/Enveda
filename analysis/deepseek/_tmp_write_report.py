from pathlib import Path
p=Path(r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/r8_tims.md')
p.write_text(r'''NO-GO (underpowered / selection-leakage caveat)

# R8 — timsTOF NP same-formula rescoring (held-out)

## Defaults rejected
- **"Just score timnp_cv500 with r8_score.py as-is (final checkpoints) and report."** Default because the split/meta already exist. Rejected: `final_*`/`v7_g_xinst_final` are full-refit on all 275,810 train mols (`train_v7_crossphys.py` `is_full_refit=True`, `train_v11_isomer_crossphys.py` Stage 2 full refit; `checkpoint_configs.json` stage=`full_refit`). Scoring them would be train-set eval. Forced: `best_validation_*` / `v7_g_xinst_best` only (r8_score_tims.py, copied; r8_score.py untouched).
- **"Use dmitriigluzdov 5-fold as the holdout."** Packaged and easy. Rejected: jnliang checkpoints were not trained on those folds; they used `timnp_cv500_meta.npz` (Murcko-scaffold exclusion + val1000 exclusion, `build_timnp_cv500.py`). "Not in fold 0" != "not trained on" for these checkpoints.
- **"Single aggregate number = done."** Rejected: the real risks here are timsTOF-NP domain shift and model-selection leakage (best_validation was early-stopped on timnp_cv500). Reported per-arm, per-bucket, pool/prefix presence, random-order control, and jitter control; selection caveat stated.

## Setup (measured)
- Holdout source: `timnp_cv500_meta.npz` (mini copy used by r5train). 116 in_train mols excluded from `cv_train_mask` (99 `timnp_val500` + 17 `scaffold_excluded_quarantine`); 104/116 have timsTOF spectra in `data/train.parquet` with `ingest_lib in {enveda-180,enveda-np-examples}` (all 104 enveda-180, adducts [M+H]+/[M-H]-/[2M+Na]+/...). Query table: `work/r8_tims_queries.parquet` (104 queries, 306 spectra rows).
- COCONUT/LOTUS: 0/104 by InChIKey14 match to `coco_meta.pkl` keys (436,389) / lotus files present; source is still enveda-180 NP library (`is_np=1` in mini meta). 
- Pools (r5_build_pools.py, unchanged logic, `--q r8_tims_queries.parquet --tag _tims`): 104/104 truth in capped pool. Full size median 8854 (p10 2756, p90 14492, min 1541, max 26498); capped 2000; 207,112 candidates.
- Scoring: `r8_score_tims.py` (best_validation only), `R8_SKIP=v10,v9`, depth 300, 2 workers x 4 threads, 104 queries, 11.4 s/query, 0.33 h. Artifacts: `work/r8_tims_scores_300.pkl`, `work/r8_tims_analysis.json`.

## Result (truth-in-scored-prefix; n_present=13/104)
Truth is in the full capped-2000 pool for 104/104, but the deterministic depth-300 prefix (same as r5) contains truth for only 13/104 (expected ~15.6 = 104*300/2000). All 13 fall in bucket 201-300 (scored n=300).

| arm (best-val) | top1 | top5 | top25 | median rank | MRR@25 (present) | top25 all-query [95% bootstrap] | random top25_all |
|---|---:|---:|---:|---:|---:|---:|---:|
| CP | 61.5% (8/13) | 100% | 100% | 1 | 0.727 | 12.5% [6.7,19.2] | 8.33% |
| V11 | 76.9% (10/13) | 92.3% | 92.3% | 1 | 0.846 | 11.5% [5.8,18.3] | 8.33% |
| z(CP)+z(V11) | 92.3% (12/13) | 92.3% | 100% | 1 | 0.929 | 12.5% [6.7,19.2] | 8.33% |
| sanpier | 53.8% (7/13) | 53.8% | 76.9% | 1 | 0.555 | 9.6% [4.8,15.4] | 8.33% |

Paired delta vs sanpier (all-query top25): CP +2.9pp [0.0,5.8], V11 +1.9pp [0.0,4.8], fused +2.9pp [0.0,5.8]. Random-order MRR@25_all control 0.01272. Per-query present ranks show V11 misses top25 once (rank 101) where CP ranks 3 / fused 12.

## Jitter / selection control (required)
Lambda grid {0,0.25,0.5,0.75,1,1.25,1.5,2,3} on z(CP)+lambda*z(V11), md5 fit/test split (46/58). Fit-selected lambda=0.5, test MRR@25_all=0.10345. Random-jitter control (same grid, 200 draws, noise sd=0.1): mean 0.09859, p95 0.10345, max 0.10345; beats mean=True, beats p95=False. Not meaningful at n_present=13 (test carries ~7 present queries).

## Caveats / verdict
- **Not clean held-out for model selection:** timnp_val500 was the CV/early-stopping validation set for these best_validation checkpoints (build_timnp_cv500.py / train_*). "Not trained on" holds for cv_train_mask; "not used for selection" does not.
- **Power:** only 13/104 truth-in-scored-prefix cases. Direction matches R5 (CP/V11/fused >> sanpier, median rank 1 on present) but CIs are wide and the all-query lift over sanpier is +1.9–2.9pp with CI touching 0.
- **NO-GO** as a stress-test confirmation: evidence is directionally consistent with R5 on timsTOF NPs, but underpowered (13 present) and selection-leaked. To make it decisive: score full capped-2000 (or stratify prefix to include truth) on a set not used for early stopping.
''', encoding='utf-8')
print('wrote', len(p.read_text(encoding='utf-8')))
