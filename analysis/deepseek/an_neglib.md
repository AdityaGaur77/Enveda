PENDING

Defaults rejected (antialgorithm):
- Trusting the leaky 0.997 train figure: it leaves other spectra of the same inchikey14 in the library, so it is identity lookup, not generalization. Held out (all spectra of the query inchikey14 removed), top-1 same-inchikey14 = 0.0%.
- Growing the library: ideas4_C_nemo rules out library growth; we only query the existing train library.
- A uniform negative-mode scorer for all molecules: p524 already library-matches negative mode, so this is a duplicate.

Q1. p524 already library-matches negative mode. cell_16 (Stage 6c D-L1) loads the train library with _DL1_ADDUCTS = ("[M+H]+", "[M-H]-"), ENABLE_N1C_DL1=True — [M-H]- train-spectra matching, ranks 2-25. cell_18 (Stage 7 apex-extlib) covers NEG adducts including [M-H]- and [M+CH2O2-H]- (the two negative test adducts: 193 + 31 spectra) via ExtLib and MassBank. Duplicate.

Q2. Most test truths are not in train. Class mix (HANDOFF §8): class 1 = reference spectra in train ~16%; class 2 + class 3 (~75%) plus PubChem-only (~9%) ≈ 84% have no train reference spectra. A train-library match returns only class-1 truths at rank 1 (already ~solved, library probe MRR ~0.93); it cannot return the ~84% absent truths at rank 1.

Q3. Honest held-out test: 300 train negative molecules, all spectra of the query inchikey14 removed, scored 5 ppm + cosine. Top-1 same inchikey14 = 0.0% (0/300) — the 0.997 was pure leak. Top-1 same-formula isomer = 63.0%; 96.7% still have a mass candidate within 5 ppm, so the library reaches wrong compounds. Cross-compound generalization ≈ 0. The analog channel (an_neg.md) is the only working negative-only signal: median rank 4, 6/12 top-5, MRR@25 0.4111.

Control: no negative-library arm is advanced (duplicate; zero held-out signal), so no insertion arm/lambda grid to tune and no jitter control to beat; 0.0% recovery is far below any jitter-control floor (~+0.003 MRR).

Verdict: NO-GO.
