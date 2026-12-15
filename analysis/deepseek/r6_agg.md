# R6-AGG — how the six e160 scorers turn spectra into one molecule score

## Defaults rejected
1. **"Robust = median, so use median."** Measured: on 3,000 clean board-identical molecules median
   loses 0.0109 MRR (0.4997 vs 0.5106) and 1.4 pt rank-1. Robust is not better.
2. **"Trimmed mean drops the bad spectrum."** Identical to median (0.4997): 94% of molecules have
   ≤4 spectra, and trimming needs 4+.
3. **"Weight spectra per group, not per spectrum."** −0.0016 MRR on all 3,000 (test half −0.0033,
   CI [−0.0083,+0.0015]). No gain.

## Status: NO-GO

## Aggregation, exact code
All lines: `analysis/outside/p531s_decoded/cell_37_dec0.py`.
- **V10** `:434,440` — global mean over all spectra (`_sc10_tot[_ci] += _c75`, `/ _nsp10`).
- **V9** `:524,527` — same global mean. **CP** `:592,616` — softmax quality weights over ≤16 spectra
  (cap `:567`). **V11** `:658-660` — no average; 4 selected spectra feed one joint encoder.
- **ICE** `:769` — candidate-set formula consensus, no spectrum aggregation. **GL** `:116-133` — `[M+H]+`-positive only.

**Ignored spectra.** GL drops 254/1,213 test spectra (193 `[M-H]-`, 31 `[M+CH2O2-H]-`, 22 `[M+Na]+`,
4 `[M+NH4]+`, 2 `[M+K]+`, 2 `[M+Cl]-`), mapping `[M+NH4]+`/`[M-H2O+H]+` to `[M+H]+` proxies. V11 uses
4 spectra, CP 16. V10/V9 cap 32 (`:454,540`); test max is 9, so inactive. Stepped CE is not ignored:
`[20,40,60]` scores once at `parse_ce` mean 40, colliding with the real `[40]` spectrum.

V10/V9 build groups (`:407,499`) but never aggregate by them; groups only batch condition encoding.
So a 2-spectrum group counts twice. Test: 1,213 spectra / 400 molecules → 996 groups, 779 singletons,
217 groups of 2; 82.5% of molecules ≥2 groups; max group size 2.

## Measurements (truth-bearing, leak-clean)
**A** — 3,000 sanpier holdout (`best_validation_model.pt`; 2,974 multi-spectrum), board-identical
timsTOF `[M+H]+` stepped-CE spectra, 31 candidates:

MRR@25 — mean **0.5106**, gmean (the patch) 0.5089, median 0.4997, rankavg 0.5040, max 0.4749.
rank-1 — mean **0.3247**, gmean 0.3230, median 0.3103, rankavg 0.3430, max 0.2830.

Aggregation matters — 76.5% of multi-spectrum molecules have ≥2 distinct
per-spectrum argmax, pairwise top-1 disagreement 0.554, mean Kendall τ 0.688 — yet the aggregate barely
moves. λ-blends fit on half 0, tested on half 1: median λ=0, gmean λ=1 (−0.0033 [−0.0083,+0.0015]),
rankavg λ=0.8 (−0.0027). **Jitter control** (same λ grid, 100 fit / 200 test draws, fit-selected):
best λ=0.1, test −0.0132. Every aggregator beats jitter.

**B** — 62 leak-clean extlib2 molecules (inchikey14 ∉ train.parquet), 4,272 cand-spectra, V9/V10 run
directly: V9 mean 0.786 / max 0.818 / median 0.786 / rankavg 0.721; V10 mean 0.806 / max 0.808 /
median 0.780. Max-pool gains +0.033 on V9 only, test-half CI [−0.001,+0.101]; jitter −0.003 (V9),
−0.037 (V10).

## Rank-1 is already locked
`:735` builds the pre-fusion order with `w_spec=0.0` ("ZERO SpecFC"); `:819-822` fuses only ranks 2–25
and asserts rank 1 fixed. The six scorers cannot change a rank-1 pick; only ranks 2–25 move.

## Smallest patch, expected sign
`:434/:440` (V10) and `:524/:527` (V9): per-group mean, then equal-weight groups (3 lines). Measured at
board-identical settings: **−0.0016 MRR**. Negative. Do not ship. Real-test scores were unmeasurable:
no truth, and the frozen candidate file has 1 candidate for 388/400 molecules.
