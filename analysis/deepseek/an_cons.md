NO-GO

# AN_CONS — consensus spectrum across collision energies

## Defaults rejected
- **Mean-intensity consensus → fingerprint net → rerank.** That is the paper's own recipe, the first thing the literature hands you, and the pipeline already averages per-spectrum scores, so a mean over spectra is the same object re-normalised.
- **Highest-CE spectrum only.** `collision_energy_ev` is a pooled list per row (164/3005 null) and each adduct group holds a median of 2 spectra, so "pick a CE" throws away most of the 62 usable molecules.
- **Cosine of the consensus against a predicted spectrum.** No predicted-spectrum model exists offline; `an_lit` already closed that line.

## What the pipeline already does
p524's main scorer (`analysis/outside/p524_decoded/cell_07.py`, module `neural_scores.py`) walks every row of `test.parquet`, scores each spectrum separately, and sets `neural_score = combined.mean(0)` — an average over spectra, with `n_spectra` as a ranker feature. It also builds merged pseudo-spectra: `casmi.spectra.merge_spectra` (`ext/ahmedberatozer__casmi26-v3-models/code/casmi/spectra.py:307`) concatenates all peaks of one ionization mode, normalises each spectrum to base peak 1, and collapses near-duplicate m/z within 0.005 Da, keeping the taller. The public engine (`frozen/fcell_32.py`) feeds that merge to FPNet and averages its logits with the per-spectrum logits; library and MetFrag-lite channels take max and mean over spectra. Merging and averaging both exist. Neither weights by prevalence nor averages intensity.

## Stage 0
75 pairs, 295 spectra (median 4 per molecule; 62 molecules yield any bin). Per-adduct consensus: 10 ppm greedy bins, kept when seen in ≥2 spectra, intensity mean √I. A bin counts as explained when a ≤2-cleavage neutral fragment of one side lands within 0.005 Da of mz − carrier − dh·H.

1055 truth-only and 1314 impostor-only consensus bins.

| statistic | Δprevalence | CI95 |
|---|---|---|
| paired, 16 molecules with both sides | −0.026 | [−0.086, +0.028] |
| pooled, 62 molecules clustered | +0.017 | [−0.030, +0.064] |
| fit half (28 molecules) | +0.021 | [−0.054, +0.096] |
| test half (34 molecules) | +0.003 | [−0.063, +0.064] |
| intensity-stratified, 2369 bins | +0.028 | — |

Median prevalence is identical: 0.667 truth-only, 0.667 impostor-only.

## Verdict
NO-GO; Stages 1–4 not run. The wash-out story requires truth-only peaks to survive across spectra more often than impostor-only peaks. They do not: every interval straddles zero, and on the half that must fit λ the gap is +0.003. The stratified estimate matching the raw one rules out "prevalence is only intensity".

Nothing is left for a consensus to add. The shipped merge keeps every peak at its strongest observation, so no truth peak is diluted by absent collision energies, and the main ranker already averages per-spectrum scores — the wash-out cure. The only axis my version had was demoting CE-specific peaks, and Stage 0 says CE-specific peaks belong to truth as often as to impostor.

Evidence: `work/an_cons_stage0.py`, `work/an_cons_stage0{,_bins}.parquet`, `work/an_cons_stage0_final.py`. Ceiling: median 2 spectra per adduct group, 13 molecules with one spectrum, so prevalence is quantised to 1/n.
