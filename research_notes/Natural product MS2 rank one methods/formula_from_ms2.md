# Molecular formula determination from MS/MS alone (no MS1 isotopes), 2018-2026

Scope note: CASMI26 gives precursor m/z, adduct label, MS2 peaks, collision energy (timsTOF = Bruker QTOF). No MS1 isotope pattern, no RT. All numbers below say whether isotopes were used. "De novo" = candidates are all formulas within a ppm window, not only database formulas. Our setting is different: candidate formulas are limited to the ~30 formulas present in PubChem/COCONUT within +-10 ppm, which is a much easier choice.

## Q1. SIRIUS fragmentation-tree formula ranking without isotopes, and ZODIAC

### Takeaway
SIRIUS run on MS/MS only gets about 45-60% top-1 on natural-product sets (NPLIB1/GNPS) and only 19-28% top-1 on NIST/MoNA in a 2026 re-benchmark. Accuracy drops hard above ~500 Da. ZODIAC (dataset-wide Gibbs sampling over a similarity network) cuts error rates 1.5x to 16x, but its published evaluations sit on top of SIRIUS scores that include MS1 isotopes.

### Cited Findings
- Fragmentation Trees Reloaded (Dührkop & Böcker; arXiv 2014/2015, J Cheminform 2016) turned tree scoring into a maximum a posteriori estimate. It reports top-1..top-5 formula accuracy on GNPS and Agilent for CHNOPS compounds and for compounds with FClBrI, but only as a figure (Fig. 4, no table). Halogen compounds are "much harder". The authors say identification "can be significantly improved by adding isotope pattern information". — [arXiv 1412.1929](https://arxiv.org/pdf/1412.1929); [J Cheminform 2016](https://link.springer.com/10.1186/s13321-016-0116-8)
- CASMI 2013 formula challenge, 12 compounds: fragmentation trees alone (no isotopes) got 8/12 correct at top-1 and 3 more in top-2. With isotope analysis added, 10/12. — [arXiv 1412.1929](https://arxiv.org/pdf/1412.1929)
- MIST-CF paper, NPLIB1 test set (GNPS natural products, mostly Bruker QTOF), SIRIUS 5.6.3 formula module, 10 ppm, 300 s timeouts, accuracy scored on formula+adduct composition: **SIRIUS 48% top-1 vs MIST-CF 71%**. SIRIUS failed (timed out) on 10.77% of spectra. Failures averaged 700.8 Da vs 378.1 Da for successes. Spectra are library MS/MS with no MS1, so no isotopes. — [MIST-CF arXiv 2307.08240](https://arxiv.org/abs/2307.08240)
- MIST-CF paper, CASMI2022 positive mode (304 spectra, accuracy over all 304): SIRIUS 5.6.3 default F+A = 0.641 (274 predicted). SIRIUS with formulas reranked by CSI:FingerID against PubChem: F = 0.516, A = 0.543, F+A = 0.678 (254 predicted). SIRIUS authors' own CASMI2022 submission: F = 0.865, A = 0.855, F+A = 0.868 (272 predicted). That submission used ion identity molecular networking plus manual curation, and CASMI2022 supplied MS1 (unverified whether isotopes were used in that submission). — [MIST-CF arXiv 2307.08240](https://arxiv.org/abs/2307.08240)
- MIST-CF also notes that SIRIUS reranks formulas by CSI:FingerID structure scores, which makes it database-dependent. In their earlier study this changed "nearly 50%" of formula annotations. — [MIST-CF arXiv 2307.08240](https://arxiv.org/abs/2307.08240)
- 2026 re-benchmark (Che, Du, Xu, arXiv 2601.00941) used SIRIUS's MS/MS scoring only ("we focus exclusively on the MS/MS-based scoring component", no isotopes). Overall top-1/5/10: **NIST 0.284 / 0.758 / 0.825; MoNA 0.193 / 0.435 / 0.500**. Top-5 by adduct: [M+H]+ 0.940 (NIST), 0.730 (MoNA); [M+Na]+ 0.750 / 0.520; [M+K]+ 0.667 / 0.160. — [arXiv 2601.00941](https://arxiv.org/html/2601.00941v1)
- FACET paper (Che, Xu, Du, arXiv 2611.01352, Oct 2026), NPLIB1 test, n = 2,194: **SIRIUS top-1/2/3 = 0.599 / 0.721 / 0.780 with the adduct known**, recall 0.912. With the adduct unknown: 0.448 / 0.540 / 0.574. CASMI2022, n = 295: SIRIUS top-1 0.780 (adduct known), 0.620 (unknown). FACET notes that SIRIUS enters halogens into its decomposition only on isotope-pattern evidence, which MS1-free spectra cannot supply. — [FACET arXiv 2611.01352](https://arxiv.org/html/2611.01352)
- ZODIAC (Ludwig et al., Nat Mach Intell 2020) reranks the SIRIUS top-50 candidates per compound by Gibbs sampling over a network of all compounds in a run. Edges come from fragmentation-tree similarity, and library hits can be anchors. "ZODIAC itself does not use isotope patterns, but these are part of the SIRIUS score that ZODIAC builds on." — [ZODIAC, doi 10.1038/s42256-020-00234-6](https://doi.org/10.1038/s42256-020-00234-6)
- ZODIAC numbers. All use SIRIUS with MS1 + MS/MS, and only compounds whose correct formula SIRIUS ranks in its top 50.
  - Dendroides (large NPs; the paper says it has "many larger compounds", 197 compounds): SIRIUS 49.75% correct vs **ZODIAC 96.95%**, a 16.5-fold drop in error rate. With adducts given (201 compounds): SIRIUS 66.17% vs ZODIAC 99.50% (68-fold).
  - NIST1950 error rate: 9.57% to 6.38%.
  - Tomato: 4.81% to 1.48%.
  - Diatoms (halogens): 12.90% to 6.45%.
  - Mice stool (chimeric, low quality): 32.56% to 18.60%.
  - All six remaining dendroides errors were [M+H]+ vs [M+Na]+ adduct confusions.
  - A ZODIAC score threshold of 0.9 gives more than 93.94% correct while keeping 52-89% of compounds.
  — [ZODIAC](https://doi.org/10.1038/s42256-020-00234-6)
- ZODIAC: the percentage of correct formulas from SIRIUS "dropped substantially for larger masses" (above ~500 Da). The ZODIAC paper's Fig. 1b shows error rate against m/z bins from 300 to 800 on dendroides. — [ZODIAC](https://doi.org/10.1038/s42256-020-00234-6)

### Inferences
- With no isotopes, SIRIUS cannot propose Cl/Br/I/S formulas well. On NPs, a de novo formula caller lands at roughly 45-60% top-1 (adduct unknown/known). That is well below the ~96% formula correctness our leader already has implicitly (wrong formula on ~4% of lists).
- ZODIAC's gain comes from co-occurring related compounds in one LC-MS run. Kaggle test spectra are independent molecules, so the network would be sparse. Expect little ZODIAC-style gain unless test spectra are true analog series (unverified for CASMI26).

### Gaps
- No exact SIRIUS 4/5/6 MS/MS-only top-1 numbers by mass bin were found in tables. Fragmentation Trees Reloaded and ZODIAC give mass trends only as figures.
- ZODIAC was not evaluated with isotopes switched off.

## Q2. Deep-learning and ML formula annotation (MIST-CF, BUDDY, FIDDLE, FACET, others)

### Takeaway
On NPLIB1 (GNPS natural products, MS/MS only), the best de novo top-1 is FACET 0.859, then MIST-CF 0.766, BUDDY 0.736, FIDDLE 0.641 and SIRIUS 0.599 (adduct known). With the adduct unknown it is FACET 0.729, MIST-CF 0.660, SIRIUS 0.448 and BUDDY 0.299. A spectrum-free "MS1 only" prior already reaches ~0.61 top-1 among 256 de novo candidates. The spectrum adds only ~13-16 points on top of that prior.

### Cited Findings
**MIST-CF** (Goldman, Xin, Provenzano, Coley; JCIM 2023, doi 10.1021/acs.jcim.3c01082). [arXiv 2307.08240](https://arxiv.org/abs/2307.08240)
- How it works: it enumerates formulas within 10 ppm for 6 adduct types. A FastFilter FFN keeps the top 256 (the true formula is "nearly always" inside those 256). For each candidate it labels MS2 peaks with subformulas, a Formula Transformer encodes them, and the model outputs an energy score. No fragmentation trees and **no MS1 isotope information**.
- NPLIB1 test, three formula-disjoint splits, top-1/2/3, trained on NPLIB1 only:
  - MS1-only baseline (no peaks): 0.609 / 0.773 / 0.833
  - FFN: 0.635 / 0.786 / 0.791
  - Transformer: 0.639 / 0.847 / 0.851
  - **MIST-CF: 0.741 / 0.878 / 0.919**
- Trained on NPLIB1 + NIST20:
  - MS1-only: 0.623 / 0.785 / 0.847
  - **MIST-CF: 0.769 / 0.897 / 0.931**
- Peak-count ablation (top-1): Np = 0 gives 0.623, 1 gives 0.673, 5 gives 0.729, 10 gives 0.754, 20 (default) gives 0.756, 50 gives 0.774.
- Accuracy falls as mass rises, and it is weak on rare adducts such as [M+K]+.
- Head-to-head on NPLIB1: MIST-CF 71% vs SIRIUS 48% top-1. SIRIUS was correct where MIST-CF was not on only ~3% of spectra, and MIST-CF was correct where SIRIUS was not on 36%.
- CASMI2022 positive mode: MIST-CF (20 peaks) F = 0.822, F+A = 0.868; (50 peaks) F = 0.842, A = 0.901, F+A = 0.862. All 304 spectra get a prediction, with no manual curation. That ties the SIRIUS team's curated submission (0.868).
- Runtime: 10 spectra under 700 Da, 1 CPU core: MIST-CF 39.3 s vs SIRIUS 112.6 s, about 4 s per spectrum. MIT license, code at github.com/samgoldman97/mist-cf.
- Third-party results:
  - Che et al. 2026, top-1/5/10: pretrained MIST-CF NIST 0.296 / 0.685 / 0.727, MoNA 0.402 / 0.655 / 0.744. Retrained in-domain: NIST 0.378 / 0.503 / 0.622, MoNA 0.744 / 0.892 / 0.915. Retraining collapsed water-loss adducts, e.g. [M+H-H2O]+ top-5 fell from 0.85 to 0.16 on NIST. — [arXiv 2601.00941](https://arxiv.org/html/2601.00941v1)
  - FACET paper, NPLIB1: MIST-CF top-1/2/3 0.766 / 0.847 / 0.879 with the adduct known, 0.660 / 0.779 / 0.838 unknown. Orbitrap subset 0.683, sulfur-containing 0.416. — [arXiv 2611.01352](https://arxiv.org/html/2611.01352)

**BUDDY / msbuddy** (Xing, Shen, Xu, Li, Huan; Nat Methods 20:881-890, 2023). [preprint rs-1927294](https://www.researchsquare.com/article/rs-1927294/latest.pdf); [Nat Methods](https://www.nature.com/articles/s41592-023-01850-x); [msbuddy docs](https://msbuddy.readthedocs.io/en/stable/)
- How it works ("bottom-up"): each MS2 fragment and its neutral loss is assigned a subformula. Precursor candidates are built from fragment + loss pairs, so only MS/MS-explainable formulas are kept. Machine-learned ranking (MLR) features cover m/z error, optional MS1 isotope similarity and formula properties. Calibrated probabilities give an FDR estimate.
- Candidate space shrinks by 42.8% on average (NIST20), and by about 20-fold at m/z 800. Wrong exclusion of the true formula happens in 0.05% of cases.
- Reference libraries (MassBank, GNPS, Fiehn HILIC, VF-NPL; 24,216 spectra / 11,667 molecules, structure-disjoint): BUDDY beats SIRIUS in top-1 by an average of 30.1%, and by up to 68.7% on VF-NPL (Orbitrap, positive). BUDDY accuracy is **93.0% for m/z < 400** (67.4% of queries) and **63.8% for m/z >= 400**.
- Whether MS1 isotopes were used for the library benchmarks is not stated in the text I read. Library spectra usually lack MS1, and the authors simulated isotopes in training (unverified).
- Experimental datasets (spectral-match ground truth): American Gut (QTOF) 88.0%, Chagas 85.9%. MS/MS improved accuracy over MS1-only in every dataset, by up to 34.2% (Chagas). Adding database meta-scores gave up to +6.2%. Tomato: top-1 93.2% even at 15 ppm tolerance.
- Calibration: 88.0% of correct annotations get p > 0.5, and 97.7% of wrong ones get p < 0.5.
- BUDDY standalone is MIT. msbuddy is pip-installable (`pip install msbuddy`) and runs locally on CPU. msbuddy's own license and per-spectrum runtime were not verified. The paper says the bottom-up approach takes large-mass queries "from hours to seconds per query".
- Third-party, FACET paper, NPLIB1, msbuddy 0.3.14: top-1/2/3 **0.736 / 0.767 / 0.776** with the adduct known, recall 0.789. With the adduct unknown: 0.299 / 0.524 / 0.677. CASMI2022 top-1: 0.790 known, 0.414 unknown. — [arXiv 2611.01352](https://arxiv.org/html/2611.01352)

**FIDDLE** (Hong, Li, Ye, Tang; bioRxiv 2024.11.25.625316; Nat Commun 16, 2025, s41467-025-66060-9). [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.11.25.625316.full.pdf); [msfiddle docs](https://msfiddle.readthedocs.io/); [PyPI msfiddle](https://pypi.org/project/msfiddle/)
- How it works: a dilated-CNN directly regresses the formula from the MS/MS. A breadth-first refinement step turns that output into valid nearby formulas, and a second network scores confidence. It can also take BUDDY/SIRIUS candidates as input. It is trained on about one million spectra (per FACET's description). Pip package `msfiddle` with pretrained models.
- Third-party, FACET paper, NPLIB1 (adduct known only): FIDDLE top-1/2/3 **0.641 / 0.667 / 0.675**, recall 0.678. CASMI2022 recall 0.766. Output is not guaranteed to be chemically valid. — [arXiv 2611.01352](https://arxiv.org/html/2611.01352)
- The authors' own top-1 numbers (NIST23 / CASMI 2016/2017) could not be retrieved: bioRxiv returned 403, Nature redirected to a login, and GitHub timed out. UNVERIFIED.

**FACET** (Che, Xu, Du; arXiv 2611.01352, 31 Oct 2026). [arXiv](https://arxiv.org/html/2611.01352)
- How it works: a feasibility automaton enumerates the complete formula set within 30 ppm (no truncation, unlike MIST-CF's 256 cap). Candidates are then scored with a learned spectrum encoder.
- NPLIB1, adduct known, top-1/2/3: **0.859 / 0.896 / 0.914**, recall 0.982. Adduct unknown: 0.729 / 0.867 / 0.893.
- Subsets with the adduct known: **Bruker Q-ToF 0.966**, Orbitrap 0.805, [M+H]+ 0.833, sulfur 0.704.
- CASMI2022 top-1, trained on NPLIB1: 0.814 known, 0.766 unknown. Trained on NIST23 + NPLIB1: 0.847 / 0.810. MIST-CF with the same training data: 0.881 / 0.736.
- Margin over MIST-CF by mass: below 300 Da +0.03 (not significant); 300-600 Da +0.11; 600-800 Da +0.12; above 800 Da +0.11 (only 64 spectra).
- The median feasible set is 22 formulas below 200 Da and about 360,000 above 800 Da.
- Enumeration speed: about 160k formulas per CPU-second. One encoder pass takes 4.6 ms, and scoring 1e5 candidates takes a median 3.4 s.
- No code or license statement was seen in the part of the paper I read (UNVERIFIED).

**Other**
- MassSpecGym in the Wild (arXiv 2606.19624) retrained MIST-CF to fix evaluation leakage. Numbers not extracted. — [arXiv 2606.19624](https://arxiv.org/pdf/2606.19624)
- MARLIN (arXiv 2607.04774) does de novo structure generation without a ground-truth formula. Numbers not extracted. — [arXiv 2607.04774](https://arxiv.org/pdf/2607.04774)
- "Spec2Formula" and the MSNovelist formula step: no separate published formula-accuracy numbers found. MSNovelist takes the formula from SIRIUS, or one the user supplies. — [MSNovelist, Nat Methods 2022](https://www.nature.com/articles/s41592-022-01486-3)
- CASMI2022 context: the best formula accuracy was 94% and the median 71%, both counted only over submitted predictions. — [MIST-CF arXiv 2307.08240](https://arxiv.org/abs/2307.08240)

### Inferences
- **The prior is most of the signal.** MIST-CF's MS1-only model (formula plausibility + mass, no peaks) reaches 0.61-0.62 top-1 among 256 de novo candidates. Peaks add about 0.13-0.15. Our candidate formulas are already filtered to ~30 database formulas, which is a strong prior in itself. That explains why our structure leader already has the right formula ~96% of the time, which beats every de novo tool's top-1 (0.60-0.86 on NPLIB1).
- timsTOF is a Bruker QTOF. FACET's Bruker Q-ToF subset (0.966) and NPLIB1 (mostly GNPS Bruker QTOF) are the closest published domain to CASMI26. Sulfur-containing formulas are the weak spot (MIST-CF 0.416, FACET 0.704).
- In CASMI26 the adduct label is given, so use the "adduct known" columns.
- The practical use is a per-formula score inside our ~30-formula window: sum or max over structures of the same formula, used as a feature or a veto. A standalone de novo call that overrides the leader is not the right use. Only a high-confidence formula call that disagrees with the leader is worth acting on, e.g. BUDDY-calibrated p > 0.9, or MIST-CF energy with a margin.

### Gaps
- No method reports MS/MS-only formula accuracy where candidates are restricted to database formulas (our exact setting).
- No timsTOF-specific benchmark.
- FIDDLE's own headline numbers are not verified.

## Q3. Does knowing the correct formula improve structure top-1, and by how much?

### Takeaway
Evidence is indirect and the gains are small. ZODIAC's formula fixes raised CSI:FingerID correct structure IDs by 0 to 6.38 points (2.80 pooled). DiffMS with oracle formulas vs MIST-CF-predicted formulas differs by <= 0.4 points in top-5 accuracy. On MassSpecGym, restricting candidates to the true formula *lowers* MIST's hit@1 (14.64% to 9.57%), because it removes the easy different-formula decoys. The ceiling for us is the ~4% of lists where the leader's formula is wrong.

### Cited Findings
- ZODIAC: better formula annotation raised CSI:FingerID correct structure annotations by between 0 (NIST1950) and 6.38 points (diatoms), and by 2.80 points in total over four datasets with library-based ground truth. — [ZODIAC](https://doi.org/10.1038/s42256-020-00234-6)
- Che et al. 2026, DiffMS top-5 structure accuracy, oracle formula vs MIST-CF pipeline formula (retrained): NIST 0.664 vs 0.662; MoNA 0.634 vs 0.630. Pretrained: NIST 0.077 vs 0.052; MoNA 0.088 vs 0.066. A generative model; MS/MS-only formula. — [arXiv 2601.00941](https://arxiv.org/html/2601.00941v1)
- MassSpecGym retrieval, at most 256 candidates, hit@1 / @5 / @20:
  - MIST, mass-based candidates: 14.64 / 34.87 / 59.15
  - MIST, formula-restricted candidates: 9.57 / 22.11 / 41.12
  - Random, mass-based: 0.37
  - Random, formula-restricted: 3.06

  Formula-restricted lists contain only isomers, so the task is harder for a good model, even though random guessing improves. — [MassSpecGym arXiv 2410.23326](https://arxiv.org/html/2410.23326)
- CSI:FingerID (SIRIUS 4 chapter): 39.4% top-1 (74.8% top-10) searching PubChem on CASMI 2016 positive, and 74.0% in a 0.5M biocompound DB. The text does not state whether the formula was given or predicted. — [SIRIUS 4 chapter preprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2019/09/preprint_sirius4.pdf)
- SIRIUS reranks formulas by CSI:FingerID structure score. Using that rerank on CASMI2022 lowered formula+adduct accuracy vs plain MIST-CF (0.678 vs 0.868). — [MIST-CF arXiv 2307.08240](https://arxiv.org/abs/2307.08240)

### Inferences
- Upper bound for CASMI26: an oracle formula can only fix lists whose leader has the wrong formula (~4%). It then helps only where the true structure becomes top-1 among the same-formula candidates. Taking MassSpecGym's formula-restricted MIST hit@1 of ~10-40% as a rough guide, the expected gain is about 0.4-1.6 points of top-1. The oracle-free version, with a real formula caller at 85-95% accuracy, will be smaller.
- The caller can also break right answers. If the leader's formula is right 96% of the time and the caller is right 86-97% of the time, a hard filter flips more correct leaders than it fixes. Use it only as a soft feature or a high-margin veto.

### Gaps
- No clean CSI:FingerID "known formula vs predicted formula" top-1 table was found. Dührkop 2015 PNAS and the SIRIUS 4 Nat Methods 2019 paper may have one; not retrieved.

## Q4. Practical: install, offline use, license, CPU runtime

### Takeaway
MIST-CF (MIT, GitHub) and msbuddy (pip) are the easiest offline CPU options, at roughly seconds per spectrum. SIRIUS's formula module runs locally, but it is a Java app and times out on large NPs. FACET's code status is unknown.

### Cited Findings
- **MIST-CF**: MIT license, github.com/samgoldman97/mist-cf, pretrained models on Zenodo 8151513. About 3.9 s per spectrum on 1 CPU core (10 spectra under 700 Da in 39.3 s). Trained on NPLIB1 (public) and optionally NIST20 (licensed). — [arXiv 2307.08240](https://arxiv.org/abs/2307.08240)
- **BUDDY/msbuddy**: standalone BUDDY is MIT on GitHub (HuanLab/BUDDY). The msbuddy Python package is on PyPI and does local ML ranking plus FDR. Per-spectrum runtime not verified; the paper says "seconds per query" for large masses. — [preprint](https://www.researchsquare.com/article/rs-1927294/latest.pdf); [msbuddy docs](https://msbuddy.readthedocs.io/en/stable/); [PyPI](https://pypi.org/project/msbuddy/0.2.2)
- **FIDDLE**: `pip install msfiddle`, pretrained models, CLI writes a CSV. License and runtime not verified. — [PyPI msfiddle](https://pypi.org/project/msfiddle/); [docs](https://msfiddle.readthedocs.io/)
- **SIRIUS**: the formula module runs locally. MIST-CF measured about 11 s per spectrum on 1 core with a 60 s timeout. It failed on 10.8% of NPLIB1 at a 300 s timeout, mostly heavy compounds. In FACET's test, SIRIUS 6.5.4 enumerated 9.1M formulas in 48 s on 16 cores. — [arXiv 2307.08240](https://arxiv.org/abs/2307.08240); [arXiv 2611.01352](https://arxiv.org/html/2611.01352)
- **FACET**: enumeration and scoring timings are given above. Code release not confirmed. — [arXiv 2611.01352](https://arxiv.org/html/2611.01352)

### Inferences
- For our setting we do not need de novo enumeration. We can score only the ~30 database formulas per window with MIST-CF's scorer (skip FastFilter) or with msbuddy's MLR features. That makes the cost well under a second per spectrum on CPU and suits Kaggle offline runs (weights as a dataset).
- The cheapest version reuses our own peak-subformula explanation: per candidate formula, compute the fraction of MS2 intensity explained by subformulas and the number of explained peaks. That is the core signal behind MIST-CF/BUDDY, and the MIST-CF peak ablation shows most of the gain comes from the top 5-20 peaks.

### Gaps
- License of the msbuddy package, FIDDLE's license, and the current SIRIUS 6 license/login terms were not verified.
- No runtime figures for msbuddy or FIDDLE were found.
