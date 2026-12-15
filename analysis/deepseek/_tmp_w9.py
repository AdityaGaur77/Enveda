from pathlib import Path
p=Path(r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/r9_tims_pipe.md')
p.write_text(r'''GO

# R9 — 3-stage deep pipeline (p531dp design) on timsTOF held-out NPs

## Defaults rejected
- **"Just trust R8 random-prefix result."** Default read of R8: 13/104 present => weak. Rejected because the prefix was random (by design) not sanpier-ranked; R8 already proved CP/V11 rank well when truth is present. The real question is stage-0 recall. Forced: test the actual 3-stage pipeline.
- **"Score full 8854-median pools."** Feasible in principle but not here (RAM-low, no prebuilt full-pool parquet; capped-2000 already built). Used capped-2000 pools (r5_pool_cands_tims.parquet, 104/104 truth present) and state the optimism: sanpier recall on full pools would be <= capped-2000 recall.
- **"Report only the default 500/100 config."** Rejected: cost/recall tradeoff is the decision. Swept sanK x depth and reported per-combo.

## Setup
- 104 queries (`work/r8_tims_queries.parquet`): timsTOF enveda-180, held out from jnliang cv_train_mask (99 timnp_val500 + 17 scaffold_excluded_quarantine). Same capped-2000 same-formula pools as R8 (truth 104/104).
- Pipeline (single process, 4 threads, best_validation only: `best_validation_crossphys.pt`, `v7_g_xinst_best`, `best_validation_v11_isomercross.pt`; sanpier `best_validation_model.pt`): stage0 sanpier on all pool -> keep top sanK; stage1 CP on sanK -> keep top depth; stage2 V11 on union needed for sweep -> fused z(CP)+z(V11). Script: `analysis/deepseek/r9_tims_pipe.py`. Artifact: `work/r9_pipe.json` (2107s).
- Capped-2000 note: full same-formula pools median 8854 (R8). sanpier stage-0 recall measured here is optimistic relative to full pools.

## Leak check (sanpier training split)
`ext/sanpier__casmi-spectrum-model-v1/spectrum_split_manifest.parquet`: 93/104 = train, 11/104 = validation, 0 test. So sanpier stage-0 is mostly train-leaky on this set. Stage-0 recall by split (capped-2000):
- san200: train 68/93 (73.1%), val 6/11 (54.5%)
- san500: train 81/93 (87.1%), val 10/11 (90.9%)
- san1000: train 89/93 (95.7%), val 11/11 (100%)
Val n=11 is small but does not show inflation vs train.

## Sweep (truth kept after stage0/stage1; final fused rank among keep1)
Random controls: stage0 recall random san200/500/1000 = 10.1%/25.1%/50.3%. Random rank in depth 50/100/200: top1 2.0/1.0/0.5%, top3 6/3/1.5%, top25 50/25/12.5%, MRR@25 0.076/0.038/0.019.

| sanK | depth | kept0 | kept1 | top1 | top3 | top25 | MRR@25 all | MRR@25 present |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 200 | 50  | 74/104 71.2% | 73/104 70.2% | 44 | 62 | 72 | 0.516 | 0.735 |
| 200 | 100 | 74/104 71.2% | 73/104 70.2% | 47 | 64 | 72 | 0.529 | 0.754 |
| 200 | 200 | 74/104 71.2% | 74/104 71.2% | 45 | 63 | 72 | 0.516 | 0.725 |
| 500 | 50  | 91/104 87.5% | 86/104 82.7% | 50 | 67 | 85 | 0.575 | 0.695 |
| 500 | 100 | 91/104 87.5% | 88/104 84.6% | 51 | 68 | 85 | 0.584 | 0.690 |
| 500 | 200 | 91/104 87.5% | 89/104 85.6% | 50 | 69 | 85 | 0.579 | 0.676 |
| 1000| 50  | 100/104 96.2%| 88/104 84.6% | 51 | 69 | 87 | 0.588 | 0.695 |
| 1000| 100 | 100/104 96.2%| 93/104 89.4% | 54 | 70 | 88 | 0.606 | 0.678 |
| 1000| 200 | 100/104 96.2%| 97/104 93.3% | 54 | 71 | 87 | 0.608 | 0.652 |

Main config (san500,d100): kept0 87.5%, kept1 84.6%, top1 49.0% (51/104), top3 65.4% (68/104), top25 81.7% (85/104), MRR@25_all 0.584. Far above random (25.1%/1.0%/25%). San500->d100 loses 3 truths vs san500 stage0 (91->88) and gains little beyond d100.

## Price (R8_SLOTS base rates, pmf over 104 timsTOF queries)
Using `r8_slots_model.py` base rates (P_R1=.49, P_25=.0846, P_625=.0331, P_abs=.392, Q=.865) and measured san500/d100 pmf (top1=0.490, top3=0.654, top25=0.817 over all 104): rank2 net +0.072 (G .083 L .011); rank2+4+6 net +0.083 (G .095 L .012); rank3+5 net +0.059 (G .062 L .003). These are upper-biased: pmf is on timsTOF held-out queries where truth is always in capped-2000 pool (100%), with sanpier train-leakage (93/104) and best_validation selection on timnp_cv500.

## Verdict
GO (pipeline mechanics). The 3-stage design works on timsTOF NPs: sanpier stage-0 keeps 87.5% at K=500 (vs 25.1% random), CP/V11 rerank survivors to top1 49% / top3 65% / top25 82% (vs 1/3/25% random-in-100). San1000 adds +3 top1 for 2x CP cost. Caveats: capped-2000 is optimistic vs full 8854 pools; sanpier saw 93/104 in training (val subset n=11 consistent but small); jnliang best_validation selected on timnp_cv500 (selection leak, same as R8). Next decisive test: full uncapped pools + sanpier-held-out-only subset (or external timsTOF NPs not in sanpier train).
''', encoding='utf-8')
print('ok', len(p.read_text().split()))
