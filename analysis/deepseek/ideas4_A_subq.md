NOTHING

## Defaults rejected

- **Extend the dual-mode neutral-mass sync (cell 17) to the other adduct pairs** (15 formate/[M+H]+, 11 [M+Na]+/[M+H]+, Na/[M-H]-, NH4, K, Cl). Rejected: `dualppm.md` replicated the cell exactly - 384 demotions changed **0 of 162** bench lists and 3/4/5/10 ppm are byte-identical; `adduct1_notes.md` prices the rank-1 version at +0.000..+0.001 against ~-0.002 false-demotion risk.
- **CE-matched library representatives**: one rep per (structure, CE) instead of one per structure, because same-compound entropy similarity is 0.27 (CE20-60), 0.55 (20-40), 0.72 (40-60) vs 0.035 for random molecules. Rejected after pricing the rank effect (below): it moves nothing.
- **Deconvolve the stepped "20,40,60" rows**: they are separate acquisitions, not merges - median 73.5% of their peaks lie in the union of the molecule's single-CE rows, size ratio 0.985 - and `ce.md` measured the per-CE alternative at -0.045..-0.079 MRR.
- **ID/ordering tricks**: nothing there (below), and inverting an id hash would be label leakage.

## What I measured

`data/test.parquet`: 400 molecules / 1,213 spectra (3.03/molecule), all timsTOF, 7 adducts ([M+H]+ 959, [M-H]- 193, formate 31, Na 22, NH4 4, K 2, Cl 2), CE buckets 20:190, 40:660 (incl. 298 stepped), 60:363; 97 dual-mode, 27 negative-only, 55 single-spectrum. The file is sorted by (molecule_id, spectrum_id); hex ids are randomly spread (mean gap 41,917 vs 41,943 expected for 400 of 2^24); 0 duplicate peak lists; no train `molecule_id` column exists to join.

Adduct labels are honest: 118 multi-adduct pairs, median |ppm| 1.19, max 5.5, none >50; within (molecule, adduct) precursor spread <=0.63 ppm.

CE kill test: on enveda-180, 147 [M+H]+ queries against same-formula candidates (<=40 structures), withholding the truth's query-CE rows in both arms - CE-blind MRR@25 **0.900** vs nearest-CE **0.897**; top-1 0.830 both; 146 ties, 1 better, 0 worse. The 0.27-0.72 score loss does not survive max-over-rows: structure reps in `train.parquet` are 66% CE 40, and every query mix that contains a 40 eV spectrum already matches.

The only pipeline-unused column is `base_peak_intensity` (set to None in frozen fcell_36:106; used once as a processing sort in the analog cell). It is concentration/CE, not identity evidence.

## Expected board gain

**0.** No arm survives: the best alternative (CE-matched reps) ties on the retrieval bench, so it cannot beat the +0.003 random-jitter null, and the mass arms are already measured no-ops.

## Exact p524 change

None. Audited: cell 17 (dual sync), cell 20/v8 mass rule, cell 38 (neutral-mass priors), cell 40 (own-CE ICE/GL), cell 42 (weak group), and `_reps()` in the embedded engine (cell 7 / frozen fcell_32).
