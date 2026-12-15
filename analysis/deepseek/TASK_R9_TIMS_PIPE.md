# TASK R9_TIMS_PIPE — offline test of the exact p531dp deep-stage design on timsTOF held-out molecules

Rules: write only under analysis/deepseek/ (scripts, work/ outputs, report). Never touch kaggle/ or HANDOFF.md. No Kaggle push/submit.
Max 2 python workers (RAM is low). Use the antialgorithm skill for any design choice. Report: analysis/deepseek/r9_tims_pipe.md,
first line GO / NO-GO, then short sections. Every arm needs a random control.

## What to test
The Kaggle cell analysis/deepseek/deep_cell.py does, per molecule: same-formula PubChem pool (±2 ppm window, formula check)
-> stage 0 sanpier score on ALL pool members, keep top DP_SAN_K=500 -> stage 1 CP on those 500, keep top DP_DEPTH=100
-> stage 2 V11 on those 100 -> fused z(CP)+z(V11) over list+100 -> top-3 outsiders inserted at ranks 2/4/6.
Your R8_TIMS run showed: fused top1 12/13 when truth is scored, but depth-300 random prefix held the truth only 13/104.
Main session (r9_san_tims.py, work/r9_san_tims.csv): sanpier on your capped-2000 pools keeps truth top300 0.79, top600 0.90.

1. Run the 3-stage design on your 104 queries (work/r8_tims_queries.parquet, spectra work/r8_tims_spectra.parquet),
   with best_validation checkpoints only (as in your r8_score_tims.py). Pools: if feasible use the FULL same-formula pool
   (median 8854) rather than the capped 2000 (the cap is optimistic for sanpier); else capped 2000 and say so.
   Report: truth kept after stage 0 / stage 1, final fused rank of truth among outsiders: top1, top3, top25, MRR; random control.
2. Leak check: is each of the 104 truths in sanpier's training split? Use ext/sanpier__casmi-spectrum-model-v1/spectrum_split_manifest.parquet
   (and molecules.parquet). Report the sanpier stage-0 recall separately for sanpier-held-out vs sanpier-train truths.
3. Sweep DP_SAN_K in {200, 500, 1000} and DP_DEPTH in {50, 100, 200}: recall vs cost (candidates scored by CP).
4. Price it: with R8_SLOTS model (analysis/deepseek/r8_slots_model.py) plug in the measured final pmf of the truth rank
   (top1/top3 share) and give expected dMRR for ranks 2/4/6 insertion.
