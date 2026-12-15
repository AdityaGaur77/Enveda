IDEA — merged-CE query rows poison the per-spectrum similarity channels; drop them from the mean aggregations (keep them for the neural encoder).

Defaults rejected: (1) rare-adduct coverage scorer (lens C, an_neg NO-GO); (2) id/ordering or split probing (no per-molecule truth, board can't verify); (3) instrument/BPI reweighting (a rerank-gate in disguise, dead family). The row-type audit below is none of these.

Evidence (all measured, scripts a4_*.py here).
- data/test.parquet = 400 molecules / 1213 spectra; 298 rows are organizer-built union spectra: collision_energy_orig "20,40,60", ev list len 3. 274/400 molecules (68.5%) carry ≥1 such row (111 with all three individual CE rows too, 151 with a subset, 12 merged-only). 262 of 373 positive-mode molecules affected.
- Construction check: merged peaks are covered by the union of the individual CE rows at only 0.71 mean (0.75 median); intensity corr 0.77 — the missing CE-20 individual's peaks live inside it. It is not new information, it is a re-normalized union view.
- Train enveda-180 has the same construction (timsTOF, 26% merged rows), so it is a legal bench with truth. Benchmark (entropy sim, top-120 peaks, refs = other structures same adduct ±0.6 Da, truth in pool; 145–150 molecules per group, a4_bench2.py): merged-only MRR@25 0.110 (trio) / 0.051 (incomplete); individuals-only 0.790 / 0.760; mean-over-all-spectra (= pipeline policy) 0.414 / 0.391. The merged row in the mean costs ~0.37 MRR on affected molecules. Median truth rank 1 → 3–4.
- Where it bites in p524: engine-1 `molecule_channels` (frozen_0465 cell 32, `lib = (u, M.max(0), M.mean(0), …)`) averages per-spectrum library similarity over ALL rows incl. merged; cell 40 ICE/GL fusion averages sim over the molecule's spectra (real_h includes merged); cell 33 analog passes all rows to ac.neighbours (max-agg — pollution only, second order). The neural encoder (cell 5) trained WITH merged rows (26% of train) — keep it untouched there.

Patch: in engine-1 compute_channels, skip rows with len(collision_energy_ev) > 1 when building specs/Q (and hence M, merge_peaks); in p524 cell 40 `_fw_*` selection exclude multi-CE rows; in cell 33 qspecs loop skip them. Repin FROZEN_B64/FROZEN_SHA256 after patching the frozen cell (mechanical, tooling exists).

Expected board gain: +0.37 offline on 68.5% of molecules in similarity space; through the trained rankers/stack assume 2–10% transfer → +0.005..+0.025 board; ~6% transfer already closes the +0.016 gold gap. Not a popularity/rerank arm — feature-integrity fix.

Kill test: bench_npc/v69-fair — rerun the library channel + final ranker with merged rows dropped vs kept on panel molecules; require the delta to beat a random-jitter control (same protocol, ≥100 draws, fit-selected, per ideas3_dsv4f) and ≥ +0.01 on merged-bearing molecules; else NO-GO.
