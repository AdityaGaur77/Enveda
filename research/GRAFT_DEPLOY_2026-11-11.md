# GRAFT overlay deployed on `ditygr` (2026-11-11)

## What is being submitted
`branch_p540` holds a copy of the p487 base (guhongbin `casmi26-v589-alex0484-extlib`, public LB 0.487)
with one added final cell: the graft overlay (`graft_overlay.py` -> notebook cell `c31.py`).

- Kernel: `ditygr/casmi26-p540-graft` (private, T4, no internet, docker image of p487:
  `gcr.io/kaggle-private-byod/python@sha256:37c64f...`).
- Dataset: `ditygr/casmi26-graft-assets` (private, ~360 MB): `graft_sublib.parquet` (1.6 MB),
  `graft_simlib.npz` (113 MB), `graft_meallib.npz` (246 MB), `graft_meakeys.parquet` (9.8 MB).
- The overlay:
  1. reads `/kaggle/working/submission.csv` (untouched on any error),
  2. skips molecules with `library_max >= 0.90` (class-1 gate, existing evidence parquet),
  3. retrieves up to 10 measured (MassBank harmonized `work/siteloc/lib.npz`) and 10 simulated
     (COCONUT/GLACIER `work/graft/simlib.npz`) parents per molecule by modified cosine with a
     10 ppm window + 0.002 Da local match and a sparse bin prefilter,
  4. grafts one substituent so the product mass matches the precursor-derived neutral mass (10 ppm),
     counts consensus across parents, dedups by canonical SMILES,
  5. inserts the best consensus product at rank 1 (`n_parents>=3, gscore>=4`, edit not `move`),
     rank 2 (`>=2 parents, g>=3`), else rank 3 (`>=2 parents, g>=2`, added 2026-11-11),
  6. writes `submission.graft.tmp.csv` -> `submission.csv`, plus `graft_overlay_audit.json`
     (fail-safe: any exception preserves the existing submission).

## Local validation (Enveda panel, 250 labelled molecules, honest: panel keys excluded from parents)
Baseline (old v62 pipeline, MRR 0.472, truth-in-list 118/250):

| Overlay | MRR | delta | gains | losses | sum dRR |
|---|---|---|---|---|---|
| no overlay | 0.472 | - | - | - | - |
| rank1 `n>=3 g>=4` + rank2 `n>=2 g>=3` | 0.564 | +0.092 | 31 | 4 | +23.0 |
| same + rank3 tier (`n>=2 g>=2`) | 0.571 | +0.099 | 36 | 4 | +24.7 |
| guard (leader vindicated) + tier 3 | **0.577** | **+0.105** | 36 | 1 | **+26.2** |

The guard: if the baseline rank-1 (leader) is itself a graft product with >= 2 parent votes, the
rank-1 insertion is demoted to rank 2 instead (it almost never should displace a
consensus-vindicated leader). On the panel this killed 3 of the 4 losses and zero wins.
The remaining loss (IOUVKUPGCMBWBT, leader only a 1-parent product) is not separable.

The 4 losses are all the same pattern: the baseline rank-1 was the true molecule and the graft product
(near-miss analog with strong consensus) was inserted above it (-0.5 MRR each, library_max = 0.0).
Three of them are sugar/coumarin "one-group-move" variants; no consensus threshold separates
these from the 19 winning rank-1 inserts, so the rule was kept as is. Rank-3 inserts never displaced
a truth (+5 hits at rank 3, no losses).

Note: the earlier "0 regressions" claim was an artifact of comparing raw rank numbers instead of MRR.
Real result: 4 regressions, 31 (later 36) gains.

## Deploy run-times (fast commit, 400 dummy rows)
~260-270 s overlay wall time; full-hidden smoke submission runs the overlay after the pipeline,
adding ~5-6 min to p487's hidden rerun.

## Board expectations (from research/GRAFT_RESEARCH_LOG_2026-11-10.md)
+0.02 to +0.05 (plausible range +0.015 to +0.08) on the 0.487 base; the panel estimate (+0.092)
is optimistic because the mock baseline is the weaker old pipeline.

## What is NOT in this submission
- No change to the p487 pipeline itself.
- No LightGBM/learned re-ranking of graft products (bench suggests it helps, not tested at deploy time).
- `graft_iso` (move-a-group isomers) is generated only when |delta| <= tol; its products all start with
  `move` and are excluded from the consensus rule, so it contributes nothing to the lists (left in for
  parity with the bench tests).

## ppm sweep
- ppm = 10 and ppm = 15 give identical panel results (precursor accuracy on this data is
  +1.8 ppm median, p95 +4.8 ppm, so the wider window admits nothing). Kept ppm = 10.

## Submission state
- 2026-11-12 01:51 UTC: v3 submitted (`58257190`, PENDING; p487 + graft overlay r1/r2/r3).
- 2026-11-12 02:29 UTC: v4 submitted (`58258076`, PENDING; same + leader-vindication guard
  (baseline leader is a graft product with >=2 parents -> rank-1 insertion goes to rank 2)
  + per-action audit). Panel: 0.472 -> 0.577. v4 is the recommended version.
- p487 (58220835) scored 0.487.
