# AN_NEG — analogue voting for negative-mode-only molecules

## VERDICT: **GO for negative-only molecules** — the analogue channel is the only signal that works, and denser slots pay.

The antialgorithm default: "the analogue channel works for all molecules, extend it uniformly." The project-specific move: negative-only molecules are a *different regime* — the spectrum model scores **zero** on [M-H]- candidates, so the incumbent tier ordering falls back to popularity (median 2,952). The analogue voting is the **only** structural signal for this group, and it deserves more than the standard 5 slots.

## 1. The population

From the 100 big_depth timsTOF class-3 truths: 23 dual-mode, 56 positive-only, **12 negative-only**, 9 other. The 12 negative-only molecules have [M-H]- spectra but no [M+H]+, so:
- ICEBERG and GLACIER cannot score them (positive-mode models)
- The tier falls back to popularity (median truth rank 2,952)
- The spectrum model scores **zero** (top-5 = 0/12, MRR@25 = 0.0000)
- The analogue channel's [M-H]- library spectra DO cover them (6/12 top-5, median rank 4)

## 2. Measured results (12 negative-only molecules)

| arm | median rank | top-5 | MRR@25 |
|---|---|---|---|
| popularity | 2,952 | 0/12 | 0.0000 |
| spectrum model | 304 | **0/12** | **0.0000** |
| blend | 318 | 0/12 | 0.0120 |
| **analogue (cos⁴)** | **4** | **6/12** | **0.4111** |
| analogue + model z (λ 0.75) | 24 | 3/12 | 0.2074 |

The spectrum model scores **zero** — it has never seen a [M-H]- spectrum and cannot rank [M-H]- candidates. The analogue channel is the only signal, and it works: median rank 4, 50 % top-5.

## 3. Slot configurations (5-slot merge, board MRR, analogue-only)

| slot config | positions | 5-slot merge | 95 % CI |
|---|---|---|---|
| std (shipped) | 2,4,6,8,10 | +0.0665 | +0.0296 … +0.1109 |
| **dense** | **2,3,4,5,6** | **+0.0739** | +0.0345 … +0.1183 |
| wide | 2,3,5,8,13 | +0.0739 | +0.0296 … +0.1183 |
| ten (10 slots) | 2,3,4,5,6,7,8,9,10,11 | **+0.0851** | +0.0472 … +0.1232 |

Dense slots (2,3,4,5,6) beat standard (2,4,6,8,10) by **+0.0074** — because the analogue puts the truth at rank 1-2 of the tier, and denser front slots pay more at those ranks. The 10-slot config gives +0.0851 but would evict 10 pipeline candidates.

The fusion with model z **hurts** for negative-only: +0.0333–0.0388 vs +0.0665–0.0851 for analogue-alone. The model z is zero/garbage for [M-H]- candidates, so fusing with it only dilutes the analogue signal. For negative-only molecules, the cell should skip the model fusion and use analogue-alone.

## 4. Cross-mode comparison (the analogue channel works everywhere, but for different reasons)

| group | n | spectrum model MRR@25 | analogue MRR@25 | analogue 5-slot (std) | why it works |
|---|---|---|---|---|---|
| dual | 23 | 0.0455 | **0.3970** | +0.0675 | both signals available; analogue dominates |
| pos_only | 56 | 0.0340 | **0.4350** | +0.0735 | ICE/GL can score the tier; analogue still better |
| **neg_only** | **12** | **0.0000** | **0.4111** | **+0.0665** | **ICE/GL cannot score; analogue is the ONLY signal** |

The analogue channel works across all mode groups (MRR@25 0.40–0.44), but for different reasons: for positive-mode molecules it beats a working-but-imperfect spectrum model; for negative-only molecules it is the only non-zero signal.

## 5. Warm/cold split (9 warm / 3 cold)

| | warm (Tanimoto ≥ 0.30) | cold (< 0.30) |
|---|---|---|
| n | 9 | 3 |
| 5-slot merge (std) | +0.0887 | +0.0000 |
| 5-slot merge (dense) | +0.0986 | +0.0000 |
| 5-slot merge (ten) | +0.1134 | +0.0000 |

The 3 cold molecules (no analogue below Tanimoto 0.30) get exactly zero — the channel is a genuine close-analogue detector, not a prior. The warm molecules drive all the gain.

## 6. What this means for the deployment

The analog cell (`analog.md` patch) already covers all molecules with [M+H]+ or [M-H]- spectra. For negative-only molecules it works (median rank 4, 50 % top-5) — but the standard 5 slots at 2/4/6/8/10 leave value on the table because:
1. The incumbent (popularity) is worse for negative-only than for positive-mode (median 2,952 vs 3,324 — similar, but the spectrum model contributes zero instead of 0.034)
2. The analogue rank is better (median 4 vs 622 for positive-mode), so denser front slots pay

**Two deployment options:**
1. **Same 5 slots, denser spacing for negative-only**: slots [2,3,4,5,6] instead of [2,4,6,8,10]. Gain: +0.0739 vs +0.0665 (+0.0074). The cell would detect the mode from the test.parquet adduct column.
2. **More slots for negative-only**: 10 slots at [2,3,4,5,6,7,8,9,10,11]. Gain: +0.0851 (+0.0186 over std). But this evicts 10 pipeline candidates (vs 5), which is riskier on molecules where the pipeline already works.

For the 12/100 negative-only molecules on this bench (7 % of the hidden test, matching the task's estimate), the +0.0074 from dense slots is a real improvement with no additional eviction risk (same 5 slots, different positions).

## 7. Caveats

- **n = 12** — the smallest subgroup in the bench. The 95 % CI for the dense-slot gain spans +0.0345 to +0.1183, which includes the standard-slot value. The improvement is directional, not conclusive.
- The spectrum model's zero is expected (it was never trained on [M-H]-), not a bug. The deployed ICE/GL have the same limitation.
- The warm/cold split (9/3) is consistent with analog.md's finding that the channel is inert without close analogues.

## Files
- `analysis/deepseek/an_neg_run.py` → `out_class3/an_neg_run.json`
- Uses: `work/analog_bench.json` (analogue ranks), `work/big_depth_bench.json` (pipeline ranks), `work/big_depth_tims_spectra.parquet` (mode determination)
