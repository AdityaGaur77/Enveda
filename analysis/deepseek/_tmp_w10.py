from pathlib import Path
p=Path(r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/r10_full.md')
p.write_text(r'''GO (downgraded vs capped-2000)

# R10 — decisive full-pool test of p531dp 3-stage pipeline

## Defaults rejected
- **"Reuse capped-2000 pools and call it decisive."** Default because they exist (R9). Rejected: cap-2000 kept truth 104/104 and made sanpier stage-0 look easy (87.5% @500). Task requires full pools; this is the actual decision variable.
- **"Treat sanpier-train truths as clean."** Default metric is overall recall. Rejected: 93/104 of the original timsTOF set were in sanpier train split (`spectrum_split_manifest.parquet`), inflating stage-0 confidence. Forced a sanpier-held-out set.
- **"Report only top25/MRR aggregate."** Rejected: pipeline failure mode is stage-0 loss on large formula pools. Reported kept0/kept1/top1/top3/top25/MRR per pool-size bucket and per sanpier-split.

## Setup
- Full pools rebuilt (script `r10_build_full_pools.py`): PubChem tier `an_time_e2e/input/pc_mass.npy,pc_off.npy,pc_smiles.npy` + POP `pc_ik14.npy`; ±2 ppm, formula check, window cap 20000 by md5(mid+ik) as `deep_cell.py` DP_WIN_CAP; no 2000 pool cap. 104 timsTOF queries: 97/104 truth in pool (7 lost to ±2ppm/win-cap), formula-pool median 8845 (p10 2750, p90 14467, max 18659), 920,952 cands.
- Sanpier-held-out honest set (`r10_sanval_queries.parquet`): 66 timsTOF enveda-180/enp mols in sanpier validation/test split AND scaffold in jnliang cv_train_mask-excluded scaffolds (from timnp_cv500_meta mini; provably not cv_train). 64/66 truth in pool, median 3532 (p10 400, p90 11346), 343,235 cands.
- Pipeline (`r9_tims_pipe.py`, best_validation only: CP best_validation_crossphys + v7_g_xinst_best, V11 best_validation, sanpier best_validation_model.pt): stage0 sanpier -> top sanK; stage1 CP -> top depth; stage2 V11 -> fused z(CP)+z(V11). sanK 500/1000, depth 100. 4 threads, 1 process.

## Results — 104 timsTOF full pools (93 sanpier-train / 11 sanpier-val)
Random controls: san500 stage0 recall 8.15%, san1000 16.30%; random rank in depth 100 top1/3/25/MRR = 1.0/3.0/25.0%/0.0382.

| set | sanK | kept0 | kept1 | top1 | top3 | top25 | MRR@25 all | MRR@25 present |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 104 full | 500 | 68/104 65.4% | 67/104 64.4% | 32 (30.8%) | 49 (47.1%) | 64 (61.5%) | 0.399 | 0.620 |
| 104 full | 1000 | 76/104 73.1% | 71/104 68.3% | 33 (31.7%) | 49 (47.1%) | 65 (62.5%) | 0.401 | 0.588 |

Sanpier-split (san500/d100): train n=93 kept0 62 kept1 61 top1 26 top3 43 top25 58 MRR 0.382; validation n=11 kept0 6 kept1 6 top1 6 top3 6 top25 6 MRR 0.545 (small n).

Pool-size buckets (san500/d100): <=2000 n=3 kept0 2 kept1 2 top1 1 top25 2 MRR 0.500; 2001-5000 n=19 (truth 16) kept0 12 kept1 12 top1 10 top25 11 MRR 0.544; 5001-10000 n=42 (truth 41) kept0 28 kept1 28 top1 13 top25 27 MRR 0.402; >10000 n=40 (truth 37) kept0 26 kept1 25 top1 8 top25 24 MRR 0.321.

## Results — 66 sanpier-held-out + jnliang-excluded (honest)
Random controls: san500 recall 28.75%, san1000 42.46%; random rank d100 as above.

| set | sanK | kept0 | kept1 | top1 | top3 | top25 | MRR@25 all | MRR@25 present |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 66 sanval | 500 | 46/66 69.7% | 43/66 65.2% | 16 (24.2%) | 28 (42.4%) | 40 (60.6%) | 0.342 | 0.525 |
| 66 sanval | 1000 | 55/66 83.3% | 48/66 72.7% | 15 (22.7%) | 27 (40.9%) | 44 (66.7%) | 0.338 | 0.464 |

Buckets (san500/d100): <=2000 n=22 kept0 18 kept1 16 top1 4 top25 14 MRR 0.285; 2001-5000 n=17 (truth 16) kept0 14 kept1 13 top1 5 top25 13 MRR 0.461; 5001-10000 n=16 kept0 10 kept1 10 top1 5 top25 9 MRR 0.373; >10000 n=11 (truth 10) kept0 4 kept1 4 top1 2 top25 4 MRR 0.227.

## Cost (seconds/molecule, 1 proc, 4 threads)
- 104 full pools: 9122s total = 87.7s/mol wall (RAM stall 50-60; first 50 = 37.2s/mol realistic). Dominated by sanpier on median-8845 pool + CP on 1000 + V11 on ~100-200.
- 66 sanval (smaller pools, median 3532): 967.5s = 14.7s/mol.

## Pricing (R8_SLOTS base rates, san500/d100 pmf)
104-full: top1 0.308 top3 0.471 top25 0.615; rank2 net +0.041 (G.052 L.011), rank2+4+6 net +0.053 (G.064 L.012), rank3+5 net +0.039.
66-sanval (honest): top1 0.242 top3 0.424 top25 0.606; rank2 net +0.030, rank2+4+6 net +0.043 (G.054 L.012), rank3+5 net +0.031.
(Uses R8_SLOTS P_abs/Q/base-rank model; pmf is over these query sets; 7/104 and 2/66 truths missing from pool reduce pmf.)

## Verdict
GO (downgraded). Full-pool san500/d100 keeps 65.4% at stage0 (vs 8.15% random) and delivers top1 30.8%/top25 61.5%/MRR 0.399 on 104 timsTOF queries — far above random but materially below capped-2000 (87.5%/49%/81.7%/0.584). The honest sanpier-held-out+jnliang-excluded 66-set confirms signal (kept0 69.7%, top1 24.2%, top25 60.6%, MRR 0.342; random 28.75%) with no sanpier-train leakage. Net pricing stays positive (+0.043 to +0.053 for rank2+4+6) but is ~half of capped-2000. Main risk: large pools (>10k) drop kept0/top25 hard (26/40, 24/40) and 2ppm/win-cap loses 7/104 truths before scoring.
''', encoding='utf-8')
print('ok', len(p.read_text().split()))
