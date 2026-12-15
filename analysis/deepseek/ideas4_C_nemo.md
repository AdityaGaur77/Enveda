IDEA

# ideas4_C_nemo — LENS C (coverage), model nemo

## Defaults rejected (antialgorithm)
- Popularity priors in any sign — dead family (HANDOFF NO-GO; p524pop -0.064, judge false positives).
- Rerank features/gates on existing channels — dead family; ICE/GL already rerank every covered channel.
- Pool/library growth — dead family; I do not grow any library, I only query the existing train library for a mode that currently has zero scorer.
- Consensus spectrum / row-variance / batch recurrence / hub deflation / list blending/RRF — dead families; not applicable to an uncovered group.

## The idea
Add a cheap negative-mode library-cosine scorer for the test molecules ICE+GL never score, and insert their top matches into the 25-list. ICE/GL cover only positive-mode `[M+H]+`/`[M+Na]+` (GL adds `[M+NH4]+`/`[M-H2O+H]+` proxies). Negative mode has no scorer at all, so those lists keep their base order with no strong signal.

## Evidence (measured in data/test.parquet, local)
- Test = 1213 rows / 400 molecules, all timsTOF.
- Adducts: `[M+H]+` 959, `[M-H]-` 193, `[M+CH2O2-H]-` 31, `[M+Na]+` 22, `[M+NH4]+` 4, `[M+K]+` 2, `[M+Cl]-` 2.
- `build_ice_input(..., covered_only=True)` (kaggle p524 cell_40.py line 54) keeps only positive `[M+H]+`/`[M+Na]+`; GL proxies stay positive. **27 molecules (6.75%) have no ICE/GL spectrum** — all negative-only: 25 `[M-H]-`, 2 `[M+CH2O2-H]-`. 98 more are partially covered.
- All 27 uncovered precursors match a train-negative structure within 5 ppm (27/27; train has 113,160 negative inchikey14s) — the library can reach them by mass.
- Negative-mode library-cosine recoverability on train (leave-one-ish-out, 600 held-ish spectra, top candidate within 5 ppm): **top-1 same-inchikey14 = 0.997, top-5 = 0.998**. Negative mode is highly library-matchable.

## Expected board gain
Task facts: ~39% of board truths are absent from our 25-list (truth median rank ~622 in the ~14k tier); ~4 rank-1 flips ≈ +0.016 board MRR (≈ +0.003–0.004 per absent→rank-1 flip on the scored set).
- Upper bound: truth inserted at rank 1 for all 27 absent molecules → 27 × ~0.0035 ≈ +0.095 board MRR (absolute ceiling; assumes exact test structures are in the negative library and all currently absent).
- Realistic: even half recovered at rank 1 (~14 flips) ≈ +0.05; rank-2..5 insertions proportionally less. Conservative expected board gain ≈ +0.02 to +0.04, with the random-jitter control as the floor that must be beaten.
- This is not library growth: it scores an already-uncovered mode with the existing library; it cannot help covered (positive) molecules, so it cannot corrupt them.

## Exact cell/line to change
kaggle/p524/casmi26-p524.ipynb, cell 40 (analysis/outside/p524_decoded/cell_40.py). Add a new cell immediately after cell 40's ICE+GL block (after line 232's `_FW.update(...status=...`) and before the overlay/STRAT cells: identify negative-only molecules (`ionization_mode` negative and no `[M+H]+`/`[M+Na]+`/`[M+NH4]+`/`[M-H2O+H]+` spectrum), compute cosine vs train-negative spectra within 5 ppm precursor mass, dedupe by InChIKey14, append unique matches not already in the list up to 25, write through submission.csv. STRAT (cell 44) runs last and only touches the positive-only weak group, so negative-only molecules keep these inserted candidates. Cost: pure numpy over ~113k negative train spectra mass-filtered by 5 ppm; seconds, no GPU — fits inside the 8.75 h guard alongside ICE/GL's 1500 s budgets.

## Cheap kill test
Score held-out train negatives (remove the query's inchikey14 group entirely) with the same 5 ppm + cosine recipe; if top-1 same-inchikey14 recovery falls well below the 0.997 train figure (e.g. < 0.5), the trick is within-compound reproducibility, not cross-compound generalization, and test transfer will fail — abandon. Also run the random-jitter control (>=100 draws, fit-selected lambda grid over insertion rank/score weight); the library arm must beat it.

## Random-jitter control
Same lambda grid over insertion position and cosine-score weight, >=100 jitter draws, fit-selected; the negative-library arm must exceed the jitter control's mean MRR before any board claim.
