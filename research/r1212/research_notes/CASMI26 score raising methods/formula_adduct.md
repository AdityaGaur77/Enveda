# Formula and adduct determination from MS/MS alone (no MS1 isotopes): accuracy, failure modes, and fixes for timsTOF natural products

Scope note: CASMI26 gives precursor m/z + stated adduct + MS/MS (several CEs), no MS1 isotope pattern, no RT, no ion mobility. Our pipeline picks a formula by consensus of retrieval engines; on leak-free sims (truth inserted) rank-1 formula is wrong in ~2.5% of lists. The questions are how often the formula is wrong in the real (truth-absent or mislabeled) case and what can detect it.

## Q1. Formula annotation accuracy from MS/MS only (SIRIUS, ZODIAC, BUDDY/msbuddy, MIST-CF, FIDDLE, FACET)

### Takeaway
With the adduct KNOWN and no isotope pattern, the best de novo tools pick the right formula top-1 in ~77-89% of spectra on the NPLIB1 natural-product benchmark (FACET 0.859-0.889, MIST-CF 0.766-0.832, BUDDY 0.736, FIDDLE 0.641, SIRIUS 0.599); on Bruker Q-ToF spectra specifically it is ~0.84-0.97. With the adduct UNKNOWN, top-1 drops by 7-44 points and most errors become adduct errors. Our ~97.5% rank-1 formula accuracy is much higher than any de novo tool because our lists are restricted to database formulas (median 2 formulas per list), so the residual risk is not ranking but list membership (wrong adduct / in-source fragment / truth absent).

### Cited Findings
**FACET (Che, Xu, Du; arXiv Nov 2026) – the most complete head-to-head, NPLIB1 test (n=2,194, positive mode, formula-disjoint split, no isotopes):**
- Adduct known, top-1 / top-3 / candidate recall: SIRIUS 6.5.4 0.599/0.780/0.912; FIDDLE 0.641/0.675/0.678; BUDDY (msbuddy 0.3.14) 0.736/0.776/0.789; MIST-CF 0.766/0.879/0.959; FACET 0.859/0.914/0.982 — [FACET, arXiv 2611.01352](https://arxiv.org/abs/2611.01352)
- Adduct unknown, top-1 / top-3: SIRIUS 0.448/0.574; BUDDY 0.299/0.677; MIST-CF 0.660/0.838; FACET 0.729/0.893 (0.777 when also trained on NIST23) — [FACET](https://arxiv.org/abs/2611.01352)
- Per subset, adduct known (SIRIUS / FIDDLE / BUDDY / MIST-CF / FACET): [M+H]+ n=1,650: 0.630/0.614/0.702/0.751/0.833; [M+Na]+ n=185: 0.427/0.670/0.751/0.768/0.897; [M+NH4]+ n=150: 0.393/0.873/0.847/0.833/0.973; [M-H2O+H]+ n=167: 0.695/0.760/0.940/0.892/0.958; **Bruker Q-ToF n=714: 0.633/0.856/0.838/0.882/0.966**; other Q-ToF 0.553/0.528/0.828/0.715/0.853; Orbitrap 0.656/0.464/0.623/0.683/0.805; sulfur-containing n=250: 0.500/0.004/0.652/0.416/0.704 — [FACET Table 3](https://arxiv.org/abs/2611.01352)
- CASMI 2022 (304 positive Orbitrap spectra, measured precursor), top-1 adduct known/unknown: SIRIUS 0.780/0.620; BUDDY 0.790/0.414; MIST-CF 0.820/0.651; FACET 0.814/0.766; with NIST23 added to training MIST-CF 0.881/0.736, FACET 0.847/0.810 — [FACET Table 6](https://arxiv.org/abs/2611.01352)
- Caveat that inflates published numbers: ~2/3 of NPLIB1 test spectra (1,410) record the THEORETICAL precursor m/z; ranking by mass error alone puts the truth first for 1,397/1,403 of those but only 127/748 measured-precursor spectra. On the 750 measured-precursor spectra FACET top-1 is 0.771 vs MIST-CF 0.723 (adduct known) — [FACET §4.2](https://arxiv.org/abs/2611.01352)
- Residual errors are near-isobars: of FACET's 310 top-1 errors (adduct known), 276 are "mass-indistinguishable"; most frequent swaps C3N<->O3H2 (2.68 mDa), C2OH2<->N3 and CN4<->O4H4 (1.34 mDa) — [FACET §4.5](https://arxiv.org/abs/2611.01352)
- Accuracy gap grows with mass: FACET-MIST-CF margin 0.03 below 300 Da (n.s.), 0.11 at 300-600 Da, 0.12 at 600-800 Da — [FACET §4.4](https://arxiv.org/abs/2611.01352)

**MIST-CF (Goldman et al., JCIM 2023):**
- NPLIB1 top-1 71% vs SIRIUS 48%; SIRIUS failed (300 s timeout) on 10.77% of spectra, failures averaging 700.8 Da vs 378.1 Da for successes — [MIST-CF, arXiv 2307.08240](https://arxiv.org/abs/2307.08240)
- CASMI 2022 positive (304 spectra, 5 ppm, no isotopes, no manual curation): formula acc 0.822, adduct acc 0.885, formula+adduct 0.868; SIRIUS (CSI:FingerID re-rank) 0.516/0.543/0.678; SIRIUS team's actual CASMI submission (IIMN + manual curation) 0.865/0.855/0.868 — [MIST-CF Table 2](https://arxiv.org/abs/2307.08240)
- Uses instrument-dependent tolerances borrowed from BUDDY: Ion trap 15 ppm, Q-ToF 10 ppm, Orbitrap/FTICR 5 ppm — [MIST-CF](https://arxiv.org/abs/2307.08240)
- SIRIUS gives identical fragmentation-tree scores to [C6H12O6+H]+ and [C6H10O5+H-H2O]+ — i.e., tree scores cannot by themselves separate an intact ion from its in-source water-loss reading — [MIST-CF](https://arxiv.org/abs/2307.08240); FACET likewise says SIRIUS's adduct-unknown mode is degenerate without MS1: 77% of spectra have ties across adduct readings, broken by listing [M+H]+ first — [FACET](https://arxiv.org/abs/2611.01352)

**Independent comparison (UNC Charlotte, arXiv Jan 2026), NIST23 and MoNA, positive mode:**
- Top-1 / top-5 formula: SIRIUS NIST 0.284/0.758, MoNA 0.193/0.435; MIST-CF (NPLIB1-pretrained) NIST 0.296/0.685, MoNA 0.402/0.655; MIST-CF retrained in-domain NIST 0.378/0.503, MoNA 0.744/0.892 — [Comparative Analysis of Formula and Structure Prediction, arXiv 2601.00941](https://arxiv.org/html/2601.00941v1)
- Top-5 by adduct (SIRIUS on NIST): [M+H]+ 0.940, [M+Na]+ 0.750, [M+K]+ 0.667, [M+H-H2O]+ 0.950, [M-H+2Na]+ 0.176; authors suggest [M-H+2Na]+ near-zero accuracy raises the question of whether the adduct label itself is right — [arXiv 2601.00941](https://arxiv.org/html/2601.00941v1)
- Note the low NIST top-1 numbers here vs FACET's: very different settings (mass tolerance unstated, different splits); treat as a pessimistic bound — [arXiv 2601.00941](https://arxiv.org/html/2601.00941v1)

**ZODIAC (Ludwig et al., Nat. Mach. Intell. 2020) — transductive network re-ranking (uses SIRIUS scores incl. isotopes):**
- Error rates SIRIUS -> ZODIAC: dendroides (NP, 75% of compounds m/z >= 605) 50.25% -> 3.05% (16.5-fold); NIST1950 9.57% -> 6.38%; tomato 4.81% -> 1.48%; diatoms (halogens) 12.90% -> 6.45%; mice stool 32.56% -> 18.60% — [ZODIAC reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf); [Nature MI](https://www.nature.com/articles/s42256-020-00234-6)
- All 6 remaining ZODIAC errors on dendroides were [M+H]+ vs [M+Na]+ confusions: the wrong formula differed from truth by exactly +C2 -H2 (21.984349 Da) vs Na-H (21.981944 Da); with correct adducts supplied, SIRIUS 66.17% -> ZODIAC 99.50% correct (68-fold error reduction) — [ZODIAC reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- Library-hit "anchors" did not improve error rate; ZODIAC score >= 0.9 gave >93.94% correct while keeping 52-89% of compounds; "novel formula" calls required ZODIAC score >= 0.98, >= 95% of MS/MS intensity explained by SIRIUS, and connection to >= 5 compounds (looser: 0.95 / 90%) — [ZODIAC reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- Authors' conclusion: adduct annotations are "very important" and hard to deduce from isotope pattern + MS/MS; recommend establishing adducts in preprocessing and combining positive and negative mode — [ZODIAC reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)

**BUDDY / msbuddy (Xing et al., Nat. Methods 2023):**
- Bottom-up: builds precursor candidates from fragment + neutral-loss formulas checked against a formula DB, shrinking the candidate space vs top-down (SIRIUS) decomposition; machine-learned ranking with FDR estimation; benchmarked on NIST20 (21,976 unique chemicals) — [BUDDY, Nat Methods](https://www.nature.com/articles/s41592-023-01850-x); [msbuddy docs](https://msbuddy.readthedocs.io/en/stable/)
- msbuddy retrieves candidates from a bundled DB of 4.19 M formulas that contains 98.1% of NPLIB1 test formulas, but its own candidate list recall was only 0.789 — [FACET](https://arxiv.org/abs/2611.01352)

**FIDDLE (2024 preprint, Nat. Commun. 2025):** regresses one formula then refines by breadth-first search and a rescoring net; takes adduct and collision energy as input; recall 0.678 on NPLIB1 and 0.766 on CASMI 2022 per FACET's re-run — [FIDDLE bioRxiv](https://www.biorxiv.org/content/10.1101/2024.11.25.625316v1); [msfiddle PyPI](https://pypi.org/project/msfiddle/); [FACET](https://arxiv.org/abs/2611.01352)

### Inferences
- De novo tools are not the right comparator for our 2.5% error: our candidates are already DB-restricted, so near-isobar errors (the dominant de novo failure) mostly vanish. The relevant failure classes are (a) adduct mislabel, (b) in-source-fragment precursor, (c) truth's formula absent. MIST-CF or FACET in adduct-UNKNOWN mode could be used as an independent "does the stated adduct look right" check per molecule.
- Bruker Q-ToF is the easiest instrument group in NPLIB1 (FACET 0.966, MIST-CF 0.882), so timsTOF-like data should be at the favourable end of these ranges.
- ZODIAC-style transductive re-ranking is legitimate on a test set (uses only test spectra); its biggest gains are on large NPs (>600 Da). It needs SIRIUS fragmentation trees for every test molecule.

### Gaps
- BUDDY's own paper numbers (top-1 on NIST20/GNPS with and without MS1) could not be retrieved (Nature/bioRxiv blocked); only FACET's independent re-run is reported here.
- No published formula accuracy for negative-mode or [M+CH2O2-H]- (formate) ions was found; all benchmarks above are positive mode.
- No paper reports formula accuracy specifically on timsTOF PASEF NP spectra; "Bruker Q-ToF" in NPLIB1 is the closest proxy.

## Q2. How often is the precursor an in-source fragment or a different adduct than labeled?

### Takeaway
In-source fragmentation (ISF) prevalence is disputed: ~70% of detectable ions in METLIN standards at 0 eV (Siuzdak/Giera) vs <10% of high-quality features in 61 plasma datasets (Li lab), with ~30-34% from other work. In curated spectral libraries the adduct/precursor field is inconsistent in roughly 1-2% of spectra (34/2,194 = 1.5% in NPLIB1 test), and wrong-adduct is the leading error once the adduct is not given (61% of FACET's adduct-unknown errors). The specific trap: [M+Na]+ read as [M+H]+ shifts the neutral formula by +C2-H2 within 2.4 mDa, so a mislabeled ion yields a fully plausible but entirely wrong candidate list.

### Cited Findings
- Siuzdak/Giera (Nature Metabolism 2024): METLIN MS/MS data of ~931,000 standards (run as mixtures of 50-100), using 0 eV spectra as an ISF proxy and a >=5% relative-intensity threshold, conclude ISF could account for >70% of peaks in typical LC-MS/MS metabolomics data — [The Analytical Scientist, 2025 debate](https://theanalyticalscientist.com/issues/2025/articles/june/the-dark-metabolome-debate-continues-siuzdak-and-giera-respond/); [Giera et al. via PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11826480/)
- Li lab (bioRxiv 2025, 61 public LC-MS plasma/serum datasets): ISF contributes <10% of high-quality features; each dataset has ~1-2,000 high-confidence compounds, over half unknown — [Systematic pre-annotation explains the "dark matter"](https://www.biorxiv.org/content/10.1101/2025.02.04.636472); contradicted in magnitude by Siuzdak/Giera above; Zamboni et al. quoted at ~30% (Giera) or 34% (Siuzdak) — [The Analytical Scientist](https://theanalyticalscientist.com/issues/2025/articles/june/the-dark-metabolome-debate-continues-siuzdak-and-giera-respond/)
- Chen et al. 2023 (Rapid Commun Mass Spectrom 37:e9519) report "widespread occurrence" of ISF for natural compounds in LC-ESI-MS (full numbers not retrieved) — cited in [PMC11826480](https://pmc.ncbi.nlm.nih.gov/articles/PMC11826480/)
- NPLIB1 (10,709 positive NP-like spectra) adduct mix: [M+H]+ 75%, then [M+Na]+, [M+NH4]+, [M-H2O+H]+, [M-2H2O+H]+, [M]+, [M+K]+; in the test split [M-H2O+H]+ is 167/2,194 = 7.6% and [M-2H2O+H]+ 35/2,194 = 1.6% — i.e., ~9% of library NP spectra were acquired with an in-source water-loss ion as precursor — [FACET](https://arxiv.org/abs/2611.01352)
- Library label errors: 34 of 2,194 NPLIB1 test spectra (1.5%) have a recorded precursor inconsistent with the annotated formula+adduct; 29 are permanently charged cations (26 phospholipids) labeled [M+H]+; 172 of 10,702 NPLIB1 spectra (1.6%) violate Senior's parity rule for the same reason — [FACET](https://arxiv.org/abs/2611.01352)
- GNPS: users often leave the default [M+H]+ adduct instead of the true one; parent mass sometimes computed from average (molar) instead of monoisotopic mass; matchms cleaning pipeline re-derives the adduct that best explains SMILES + precursor m/z — [de Jonge et al., J Cheminform 2024](https://link.springer.com/article/10.1186/s13321-024-00878-1); parent-mass-entered-as-precursor occurs 359 times in all of GNPS — [matchms issue 616](https://www.github.com/matchms/matchms/issues/616)
- MassSpecGym filters out spectra whose adduct-derived parent mass disagrees with the SMILES mass — evidence such mismatches exist at non-trivial rates in MoNA/GNPS/MassBank — [MassSpecGym, arXiv 2410.23326](https://arxiv.org/pdf/2410.23326)
- ZODIAC dendroides: automated preprocessing assigned the wrong adduct to 3 of 201 compounds (1.5%), making the correct formula unreachable — [ZODIAC reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- When adduct must be inferred, 362 of FACET's 594 errors (61%) are wrong-adduct; a prior penalizing water-loss readings ([M-H2O+H]+, [M-2H2O+H]+) raised top-1 from 0.731 to 0.777, and every corrected spectrum had been mis-read as in-source water loss — [FACET §4.5, 4.7](https://arxiv.org/abs/2611.01352)
- IIMN (24 datasets): NH4, Ca, K adducts and in-source fragments are "commonly observed" but rarely considered; [M+H]+ and [M+Na]+ of the same compound usually do NOT connect in MS2 networks because they fragment differently — [Schmid et al., Nat Commun 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8219731)
- CASMI 2022 positive-mode truth adducts were only [M+H]+, [M+NH4]+, [M+Na]+ — [FACET](https://arxiv.org/abs/2611.01352)

### Inferences
- Exact formula shifts for mislabels (stated [M+H]+, true ion different): true [M+Na]+ -> listed neutral = true + Na - H = +21.9819 Da ≈ true formula +C2 -H2 (Δ 2.4 mDa ≈ 4 ppm at m/z 600, 8 ppm at 300), so falls INSIDE ±10 ppm; true [M+NH4]+ -> listed neutral = true + NH3 exactly; true [M+H-H2O]+ -> listed neutral = true - H2O exactly; true [M+K]+ -> listed neutral = true + 37.9559 Da (no common CHNO equivalent; likely a sparse/odd list). Each of these makes the WHOLE list wrong while the ±10 ppm window still contains plausible DB formulas, so truth-insertion sims cannot see it.
- Diagnostics computable from our data: (1) for stated [M+H]+, check whether the MS/MS shows a fragment at precursor - 21.98 (no; Na adducts rarely lose Na as neutral) or a dominant m/z 23 / Na-containing fragments (Na adducts often give weak, sparse spectra and fragments that retain Na); (2) a list whose top candidates all explain fragments only after a -H2O first step is consistent with the precursor itself being an in-source water-loss ion; (3) a stated [M+H]+ whose best candidate is a quaternary/permanently charged cation needs [M]+ handling (formula off by one H).
- Base rate to plan with: ~1.5% adduct/precursor inconsistencies in curated libraries; for a competition set built from instrument data with assigned adducts, a few percent is plausible but unmeasured. This is the same order as our 2.5% sim error, so it could double the true formula error rate.

### Gaps
- No source gives the rate at which a timsTOF NP feature's MS/MS precursor is an in-source fragment; all ISF numbers are Orbitrap/QTOF metabolomics or METLIN standards.
- No library-wide percentage of adduct mis-annotation for GNPS/MassBank/MoNA was found (only counts of specific error types and filtering steps).
- Frequency of dimers ([2M+H]+, [2M+Na]+) as MS/MS precursors in NP data: not found.

## Q3. timsTOF mass accuracy and formula density in ±5/±10 ppm windows

### Takeaway
timsTOF Pro spec is <0.8 ppm RMS with internal calibrant (MS1); real MS/MS fragment errors are larger (practice uses 10 ppm for Q-ToF). At ±10 ppm the de novo CHNOPS formula count rises from a handful at m/z 200 to hundreds at 600 and ~1,000 at 1,000 Da, but restricting to CHNO cuts this ~10x, and DB restriction leaves the ~2 formulas we see.

### Cited Findings
- timsTOF Pro: mass accuracy with internal calibrant "better than 800 ppb RMS error", resolution 50,000 FSR at m/z 1222 — [HKU CPOS instrument page](https://cpos.hku.hk/?p=488)
- Instrument tolerances used in tool benchmarks: Q-ToF 10 ppm, Orbitrap 5 ppm, ion trap 15 ppm (BUDDY/MIST-CF defaults) — [MIST-CF](https://arxiv.org/abs/2307.08240); max instrument tolerance in NPLIB1 is 15 ppm; FACET enumerates at 30 ppm — [FACET](https://arxiv.org/abs/2611.01352)
- Formula density (FACET element set C,N,O,P,S,Cl,F,Br,I,H, 30 ppm, RDBE >= 0): [M+H]+ at m/z 335.222 admits 145 formulas in ±10 mDa; median feasible set 22 formulas below 200 Da and ~360,000 above 800 Da; grows ~3.6x per 100 Da; 72% of NPLIB1 test spectra have >256 feasible formulas — [FACET](https://arxiv.org/abs/2611.01352)
- Keeping only the 256 formulas closest in mass would drop 4.6% of correct formulas overall and 13.1% for measured precursors (i.e., mass error alone is a weak ranker on measured data) — [FACET](https://arxiv.org/abs/2611.01352)
- ZODIAC observed real mass deviations >10 ppm on some MS/MS peaks (needed 15 ppm) in low-quality data, causing high-confidence formula errors — [ZODIAC reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- Own computation (not from a paper; script enumerating neutral CcHhNnOoP<=3S<=3 with even-electron integer RDBE >= 0, H/C 0.2-3.1, N/C <= 1.3, O/C <= 1.2, P/C <= 0.3, S/C <= 0.8; single example masses, so counts are noisy): neutral mass ~200 Da: 1 (5 ppm) / 3 (10 ppm); ~300: 8/18; ~400: 27/46; ~500: 42/91; ~600: 97/204; ~800: 283/559; ~1000: 568/1,142. CHNO only: 200: 1/1; 300: 2/4; 400: 3/7; 500: 7/14; 600: 11/23; 800: 27/53; 1000: 49/98. Script: C:\Users\adity\AppData\Local\Temp\claude\s\227443161696\scratchpad\count_formulas.py

### Inferences
- Halving the window from ±10 to ±5 ppm halves the de novo formula count at every mass; for DB-restricted lists the gain is smaller but free if the stated precursor m/z is a measured timsTOF value with sub-ppm to few-ppm error. Whether CASMI26 precursor m/z is measured or theoretical should be checked (FACET shows theoretical precursors make mass error a near-perfect ranker).
- P and S (and halogens) are what blow up the candidate count; NPs are mostly CHNO, so a prior against P/S/halogen formulas when fragments give no evidence for them is a cheap filter (but note FACET's sulfur subset is where learned rankers fail most, e.g., FIDDLE 0.004).

### Gaps
- No peer-reviewed measured MS/MS fragment ppm error distribution for timsTOF small-molecule PASEF data was found; vendor spec is MS1 with internal calibrant.
- Seven Golden Rules (Kind & Fiehn 2007) pre-date the 2019 window; no newer paper with formula-count tables per ppm was found beyond FACET's figures.

## Q4. Can fragment-explained intensity reliably reject wrong formulas? Decision rules

### Takeaway
Explained intensity is a useful sanity filter (ZODIAC uses >= 90-95% explained for confident novel calls) but is weak for discriminating the top competitors: competing formulas usually differ by small atom exchanges and explain almost the same fragments, and an intact-ion formula and its water-loss/adduct-shifted reading get identical fragmentation-tree scores. Adduct-aware learned scorers and dataset-level (network) consistency are what separate them.

### Cited Findings
- ZODIAC confident novel-formula rule: ZODIAC score >= 0.98 AND >= 95% of MS/MS intensity explained by the SIRIUS tree AND >= 5 network neighbours; looser rule 0.95 / 90% — [ZODIAC reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- High-confidence ZODIAC errors: true and wrong formula trees annotated most peaks identically, differing only in high-mass fragments; one wrong candidate won by explaining many LOW-intensity peaks the true formula could not — [ZODIAC reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- No difference in library-cosine score between ZODIAC's correct and incorrect formula assignments — [ZODIAC reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- Fragmentation-tree scores are identical for [C6H12O6+H]+ and [C6H10O5+H-H2O]+ readings — [MIST-CF](https://arxiv.org/abs/2307.08240); SIRIUS ties across adduct readings for 77% of spectra without MS1 — [FACET](https://arxiv.org/abs/2611.01352)
- FACET resolves the water-loss ambiguity with an explicit prior (-1 for in-source water-loss adducts, 0 otherwise) because both readings "always compete at exactly the same mass"; gain +4.6 points top-1 — [FACET](https://arxiv.org/abs/2611.01352)
- MIST-CF's per-candidate subformula annotation of fragment peaks (15 ppm subformula tolerance) transfers better across instruments than a shared encoding (CASMI 2022 adduct-known 0.881 vs FACET 0.847) — [FACET](https://arxiv.org/abs/2611.01352); [MIST-CF](https://arxiv.org/abs/2307.08240)
- Sodium-ionized compounds can produce protonated fragments, which confuses [M+H]+/[M+Na]+ interpretation — [ZODIAC reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- Multi-CE / multiple spectra per molecule: not directly benchmarked in any formula paper found. MIST-CF performance increases with more subformula peaks (top-1 0.673 -> 0.756 going from few to 50 max peaks) — [MIST-CF](https://arxiv.org/abs/2307.08240)

### Inferences
- Practical rule set for CASMI26 (derived, untested): flag a molecule as "possible whole-list error" when (a) the best candidate formula explains < ~80-90% of summed intensity across CEs at 10 ppm, AND (b) an alternative ion reading (Na<->H via ±C2H2-equivalent shift, NH4 via ±NH3, in-source -H2O, [M]+ vs [M+H]+) explains substantially more intensity. Use this only to re-weight, not to replace, since we cannot add candidates outside the given list.
- Because explained intensity cannot separate an intact formula from its water-loss reading, a size/coverage signal is better: if the precursor is truly [M+H-H2O]+, no fragment shows a neutral loss of H2O from the precursor as readily, and the "true" intact formula (listed formula + H2O) would not be in the list at all — so this case is undetectable inside a fixed list except as uniformly poor scores.
- Transductive option: a ZODIAC-like consistency pass across all test molecules (shared fragments/losses) could re-rank formulas within each list; ZODIAC's biggest gains were on large NP compounds, which matches CASMI26's hard tail.

### Gaps
- No paper quantifies the explained-intensity distribution for correct vs wrong DB-restricted formulas, nor ROC numbers for an explained-intensity threshold.
- No benchmark of multi-collision-energy merging for formula determination was found.
