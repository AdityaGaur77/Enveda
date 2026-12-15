# Generating the missing candidate structure for NP MS/MS identification (2023-2026)

Context: CASMI26, MRR@25. About 39% of truths sit outside our top 25: most are deep in a ~14k PubChem ±10 ppm window (median rank ~600), and ~10% are in no database. Our own edit generator finds the truth 30% of the time but ranks the wrong site isomer first.

## 1. De novo / generative structure elucidation: what top-k is achievable?

### Takeaway
On MassSpecGym, de novo exact-match is still low. The audited best is FRIGID at 9.05% top-1 / 12.23% top-10. MS-GPT reports 10.2% / 13.2% (code and checkpoints released). On NPLIB1 (natural products) the best numbers are about 14-17% top-1 and 25-28% top-10. All of these assume an **oracle molecular formula**. With a predicted formula they will be lower, and none of them beats retrieval when the truth is in the database. Claims above 18% top-1 on MassSpecGym were either retracted after audit or remain unverified.

### Cited Findings
- FRIGID (Coley group, 2026) is a diffusion language model. It goes spectrum → fingerprint + formula → structure, and was trained on up to 1B unlabeled structures. At inference, ICEBERG forward simulation flags inconsistent fragments, which are then remasked and re-denoised. — [FRIGID arXiv 2604.16648](https://arxiv.org/abs/2604.16648)
- FRIGID Table 1, oracle formula:
  - NPLIB1: FRIGID 14.16% top-1 / 25.27% top-10 (Tanimoto 0.51 / 0.58); FRIGID-base 13.31% / 20.15%; DiffMS 8.34% / 15.44%; MS-BART 7.45% / 10.99%; MIST+MSNovelist 5.40% / 11.04%; MADGEN 2.10% / 2.39%; Spec2Mol 0%.
  - MassSpecGym: FRIGID 9.05% / 12.23%; DiffMS 2.30% / 4.25%; MADGEN 1.31% / 1.54%; MS-BART 1.26% / 1.28%; MIST+MSNovelist 0% / 0%.
  - Source: [FRIGID HTML v3](https://arxiv.org/html/2604.16648v3)
- FRIGID compute: 247M parameters, 6.58 s/spectrum for the backbone and ~41.3 s/sample with 10 refinement rounds, measured on one RTX 6000 Ada. DiffMS (53.2M) takes 131.2 s/spectrum, and DiffMS + ICEBERG takes 1423 s/sample. The paper says code and models are available at github.com/coleygroup/FRIGID. — [FRIGID HTML v3](https://arxiv.org/html/2604.16648v3)
- "MassSpecGym in the Wild" audit (2026) found evaluation problems in ≥17 of 26 MassSpecGym papers:
  - FRIGID v2's 18.29% / 22.00% came from test-informed synthetic augmentation; the corrected figure is 9.05% / 12.23%.
  - MIST+MolForge's 31.75% / 40.55% came from a batching padding-mask bug; corrected it is 3.29% / 5.65%.
  - Matching on the full 27-char InChIKey instead of the 14-char connectivity layer drops FRIGID to 4.97% / 6.80%.
  - MassSpecGym v1.5 adds decoder pretraining sets with test analogs (Tanimoto ≥ 0.7) removed and a data-safe model zoo (MIST 4M-aug, MIST-CF, ICEBERG, GLACIER, DreaMS).
  - Source: [arXiv 2606.19624](https://arxiv.org/html/2606.19624)
- The same audit measured formula determination:
  - Data-safe MIST-CF top-1 formula accuracy is 32.14%.
  - MIST retrieval hit@1 is 52.84% with the ground-truth formula.
  - Random retrieval rises from 0.43% to 12.98% once candidates are filtered by the true formula.
  - Source: [arXiv 2606.19624](https://arxiv.org/html/2606.19624)
- MS-GPT (2026) queries a molecule language model with a band of spectrum-derived fingerprints (active-bit density calibration plus a LoRA adapter), then pools the samples and ranks them by frequency and posterior similarity. It reports NPLIB1 17.1% top-1 / 27.6% top-10 and MassSpecGym 10.2% / 13.2%. Inference cost grows near-linearly with pool size. Code and checkpoints: github.com/VIKI623/MS-GPT. — [arXiv 2607.23607](https://arxiv.org/abs/2607.23607)
- DualLGD (2026, atom/bond dual-stream graph diffusion) claims 34.37% top-1 on NPLIB1 and 23.89% on MassSpecGym, "~3x previous SOTA". It gives no code link and does not state whether the formula is an oracle. Treat as unverified, since it predates the audit above. — [arXiv 2605.07048](https://arxiv.org/abs/2605.07048)
- Test-time tuned language model (Mismetti et al., 2025) predicts SMILES end-to-end from spectrum + formula and adapts to each spectrum at test time. It reports 3.16% top-1 on a filtered MassSpecGym and 2.77% on the full comparison (vs DiffMS 2.30%), and test-time tuning takes ~13-15 h on 4 GPUs per dataset. — [arXiv 2510.23746](https://arxiv.org/html/2510.23746v1); [OpenReview PDF](https://openreview.net/pdf/435aacca8721f135ad31e0056a7e8d463a1db1f6.pdf)
- SOUR (Coley group, Dec 2026) trains on synthetic spectra that forward simulation selects for relevance to the query, and corrects candidates at test time by comparing them with re-simulated spectra. It claims SOTA but the abstract gives no numbers. Code: github.com/coleygroup/SOUR. — [arXiv 2612.12176](https://arxiv.org/abs/2612.12176)
- Pretraining the fingerprint-to-structure decoder "significantly enhances generalisation". — [Neo et al., arXiv 2508.04180](https://arxiv.org/html/2508.04180v1)
- MADGEN's scaffold-based two-stage generation reaches 12.4% top-10 with an oracle scaffold but only 1.54% with its own scaffold retriever. Early MSNovelist/MS2SMILES numbers (~45%) are "likely inflated by leakage". — [MDPI Molecules review 2026](https://www.mdpi.com/1420-3049/31/5/769)
- MS2Mol (Enveda, 2023) is a seq2seq transformer for de novo NP structures and comes with **EnvedaDark**: 226 NP spectra not in major databases.
  - One abstract version reports 21% "close match" and 62% "meaningful similarity".
  - A later version reports 98% / 63% at those thresholds, but only for the top 10% most confident predictions.
  - No exact-match number was found.
  - Sources: [ChemRxiv MS2Mol](https://chemrxiv.org/engage/chemrxiv/article-details/6492507524989702c2b082fc); [BioSpace press release](https://www.biospace.com/enveda-biosciences-unveils-new-ai-algorithm-to-unlock-nature-s-chemical-code)

### Inferences
- Even at the best audited rates (~10-17% top-1 with an oracle formula), de novo generation would recover only a small part of our ~10% "in no database" group. The formula is not given in CASMI26 (and MIST-CF top-1 formula is only 32%), so expect less. Using de novo output as a few tail slots (positions 20-25) is a cheap hedge. Do not expect it to replace retrieval ranks.
- NPLIB1 numbers are roughly 1.5-2x the MassSpecGym numbers, so NP-like data is somewhat easier for generators. The hidden test is NP timsTOF, which is closer to NPLIB1 in chemistry but not in instrument.
- Compute on 2xT4: FRIGID-base at ~6.6 s/spectrum on an RTX 6000 Ada is plausibly ~15-25 s on a T4 (unmeasured guess). With refinement (~41 s on Ada) it is plausibly 2-3 min per spectrum on a T4. For 1,000 test spectra that is ~4-7 h for the backbone alone on two T4s, which is tight in a 9-hour budget. Generating only for low-confidence spectra keeps it feasible. Checkpoints must be uploaded as a Kaggle dataset because there is no internet at inference.
- Our failed "dnv1" was small and probably not pretrained on a large structure corpus. The literature's main gains come from pretraining the decoder on 100M-1B structures (FRIGID, MS-GPT, Neo et al.), so a released pretrained decoder is the thing to try, not a home-trained one.

### Gaps
- No CASMI 2022/2026 de novo results were found for these models. No timsTOF-specific de novo evaluation was found.
- No numbers were found for MassGenie, Spec2Mol on NPs beyond 0%, or LLM-agent approaches (e.g., GPT-based elucidation) on MassSpecGym.
- MS2Mol's exact-match accuracy and its code release status were not found; the ChemRxiv full text returned 403.
- DualLGD and SOUR numbers were not checked against their full text.

## 2. Biosynthesis-aware enumeration and NP libraries: size vs PubChem

### Takeaway
NP libraries are 3-4 orders of magnitude smaller than PubChem: COCONUT 2.0 ~695k, SuperNatural 3.0 ~449k, NPAtlas ~33k microbial. That makes them good priors but poor at coverage. The most promising 2024-2026 "generate the missing structure" approach is **FOAM**, a formula-constrained graph genetic algorithm seeded from PubChem formula matches and scored by ICEBERG. With the truth removed from the seeds it still *encounters* the truth in 68% of NIST20 searches. Its problem is the one we see: decoys outrank the truth, so top-1 drops.

### Cited Findings
- FOAM (Coley group, Feb 2026), [arXiv 2602.07709](https://arxiv.org/abs/2602.07709); details from the [HTML version](https://arxiv.org/html/2602.07709v1) unless noted:
  - **Method:** a formula-constrained graph genetic algorithm with ICEBERG spectral simulation as the fitness function. Seeds are formula-matched PubChem structures (Jan 2024 cache), capped at the top 200 by ICEBERG score. On MassSpecGym, 100 DiffMS samples per spectrum are added to the seeds. The true molecule is removed from the seeds by first-layer InChI.
  - **NIST20:** truth encountered in 68.1% of searches (50.6% within 3 generations). After 3 generations, 31% top-10 and 11% top-1 exact match. Failures are attributed mainly to spectral-prediction error, and 95.2% of searches met at least one decoy.
  - **MassSpecGym:** FOAM (DiffMS + PubChem) gets 1.50% top-1 but 10.28% top-10 (Tanimoto 0.53, MCES 6.06), against DiffMS's 2.30% / 4.25%. FOAM encounters the truth in 33% of searches after one generation, against 5.8% for DiffMS samples alone. Top-1 drops because decoys score higher spectrally than the truth.
  - **Compute:** ICEBERG call caps of 7,500 (NIST20) and 1,500 (MassSpecGym) per spectrum. A run takes ~3 min/spectrum on MassSpecGym and ~20 min on NIST20 for the full search. ICEBERG scores 500 molecules × 3 collision energies in ~30 s on an H100. The DiffMS seed samples took ~1 week on 6 H100s.
  - **Code:** github.com/coleygroup/foam; weights and PubChem/DiffMS seed caches at Zenodo doi:10.5281/zenodo.18502041.
- ICEBERG gave a 46% relative improvement in top-1 retrieval (29% vs 20%) on a challenging NP dataset against the next best model. — cited via [search summary of ICEBERG paper, arXiv 2304.13136](https://arxiv.org/html/2304.13136v2)
- Glycoside expansion: most aglycone product ions are conserved in the MS/MS of their glycosides, even without [M-sugar] losses. Adding hexose/pentose masses to 3,057 aglycone spectra lets standard search match glycosides. However, sugar identity and position stay at "positional classification" level, because MS/MS cannot tell hexoses (or pentoses) apart. — [Anal. Chem. 2023, PMC11493435](https://pmc.ncbi.nlm.nih.gov/articles/PMC11493435/)
- PlantMAT enumerates aglycone × glycosyl × acyl combinations for saponins and glycosylated flavonoids and filters them with MS/MS rules. — [ResearchGate](https://www.researchgate.net/publication/365696198_Novel_Method_for_Comprehensive_Annotation_of_Plant_Glycosides_Based_on_Untargeted_LC-HRMSMS_Metabolomics)
- "Synthetic multiplexing" (bioRxiv, Nov 2025) builds an MS/MS reference library of biologically inspired, synthesized molecules. 91% of them were absent from structural databases, and searching the library raised annotation rates by 17.4%. — [bioRxiv 2025.11.18.689170](https://www.biorxiv.org/content/10.1101/2025.11.18.689170.full.pdf)
- MassKG (2024) does knowledge-based in silico fragmentation for NP annotation. — [PMC11415640](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11415640/)
- Library sizes:
  - COCONUT 2.0 (NAR 2025): 695,133 molecules, 63 collections, 53,092 organisms, per the Zenodo release. — [Zenodo](https://zenodo.org/records/13897048); [PMC11701633](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11701633/)
  - SuperNatural 3.0: 449,058 compounds. — [SuperNatural 3.0](https://bioinf-applied.charite.de/supernatural_3); [PMC9825600](https://pmc.ncbi.nlm.nih.gov/articles/PMC9825600)
  - LOTUS: >750,000 structure-organism pairs (pairs, not unique structures). — [eLife LOTUS](https://elifesciences.org/articles/70780)
  - NP Atlas: 32,552 microbial NPs in a 2024 table (version unclear). — [PMC11421215 table](https://pmc.ncbi.nlm.nih.gov/articles/PMC11421215/table/tbl1); [NPAtlas 3.0, NAR 2025](https://pubmed.ncbi.nlm.nih.gov/39588755/)

### Inferences
- FOAM is the closest published analogue to what we need, and it confirms our own diagnosis. Generation is not the bottleneck: FOAM encounters the truth in 33-68% of searches and we hit 30%. The scorer that separates the truth from same-formula decoys is. A FOAM-style generator only pays off for MRR@25 if (a) its output is pooled with the PubChem window and (b) slots are spent as a hedge across the top few generated isomers rather than betting on one.
- MRR arithmetic for the site-isomer problem: if a generated set of k site isomers contains the truth ~30% of the time, placing all k in consecutive slots near the top earns ~1/(r..r+k) partial credit. Ranking by a weak scorer earns ~0 when it picks the wrong isomer. With k ≤ 5 at slots 2-6, the expected gain per covered molecule is ~0.2-0.3 × 0.3. This should be tested offline on the clean simulation judge (sanpier holdout) before any board push.
- Sugar/acyl enumeration is useful mainly for the "in no database" fraction. Since MS/MS cannot resolve hexose identity or position, emit one representative per (aglycone, sugar count, attachment class) rather than every stereo/positional variant.
- NP libraries (COCONUT/LOTUS/SuperNatural) work best as a **prior feature** (membership, or organism-taxon match as in Taxonomically Informed Scoring) for reranking the PubChem window, not as the candidate source, because they miss most of PubChem.
- Running ICEBERG on a T4 at FOAM scale (1,500 calls per spectrum) is likely ~5-10x slower than an H100: a rough estimate is 0.5-2 min per spectrum. A 9-hour run could only cover a subset of low-confidence spectra, say a few hundred, and only if precomputed seeds are shipped as a dataset.

### Gaps
- BioTransformer, MINE (metabolic in silico network expansion) and reaction-rule enumeration: no 2024-2026 MS/MS benchmark numbers were found in this pass.
- No unique-2D count for LOTUS and no exact NPAtlas 3.0 count were found. The current PubChem compound count was not verified.
- The FOAM results for the NIST20 truth-absent setting come from a figure, not a table, and no per-mass breakdown was reported in the text.

## 3. Two-stage deep retrieval: rescoring the full mass window, then a strong model on a shortlist

### Takeaway
On MassSpecGym v1.5, a data-safe two-stage system (DreaMS + fingerprint ensemble, then a reranker) reaches 31.05% Recall@1 (+10 points over stage 1) and 72.62% Recall@20. Reranking cannot recover a truth the shortlist missed, and a large share of the signal is spectrum-independent candidate prior. The audit also shows a spectrum-blind "PubChem default ranking" reaching ~50% hit@1 on MassSpecGym candidate sets. This candidate-prior effect could be real or an artifact for our PubChem windows and should be measured.

### Cited Findings
- Two-stage audit on MassSpecGym v1.5 (17,556 test spectra), [arXiv 2611.28096](https://arxiv.org/abs/2611.28096):
  - **Architecture and gains:** stage 1 is a data-safe DreaMS encoder + composite fingerprint ensemble; stage 2 is a support-gated reranker. Final Recall@1 is 31.05% (+10.05 points over stage 1) and Recall@20 is 72.62%.
  - **Spectrum dependence:** swapping in another molecule's spectrum with the same adduct and mass drops Recall@1 by 9.0 points. A training-mean spectrum still gets 13.75% Recall@1.
  - **What helps:** mass-feasibility features add Recall@1. Learned peak-fragment similarity does not beat constant candidate-relative coverage.
  - **Shortlist ceiling:** reranking "cannot recover a ground-truth molecule absent from the shortlist".
- Spectrum-blind baselines on MassSpecGym candidate sets: "PubChem default ranking" gets 49.98% hit@1, and ranking by number of chiral atoms gets 4.88%. These exploit candidate-set bias, which the audit leaves as an open problem. — [arXiv 2606.19624](https://arxiv.org/html/2606.19624)
- SMILES-canonicalization shortcuts inflated retrieval numbers:
  - DreaMS+ChemBERTa alignment: 82.41% → 6.70% hit@1.
  - Chemformer two-stage: 63.89% → 7.60%.
  - Source: [arXiv 2606.19624](https://arxiv.org/html/2606.19624)
- GLMR: contrastive pre-retrieval, then a generative-model rerank. — [arXiv 2511.06259](https://arxiv.org/html/2511.06259v1)

### Inferences
- With a median truth rank of ~600 in a 14k window, our stage-1 recall at a few hundred is probably the binding constraint. One fix is a stage-1 union of several cheap scorers (DreaMS cosine, MIST fingerprint, formula/mass-feasibility), with recall@300 measured on the clean judge. Another is ICEBERG/FraGNNet-style forward simulation over the top ~300. A stronger single scorer alone is not enough.
- The ~50% hit@1 from "PubChem default ranking" implies PubChem order (CID age / popularity) is a strong prior on MassSpecGym-style candidate sets. If our hidden-test truths are known NPs, a popularity/age feature (CID, literature count, NP-database membership) could lift buried truths cheaply. This must be checked on our own leak-free sim, because it may not transfer to Enveda's NP extracts.

### Gaps
- No paper was found that reports recall gains specifically for rescoring a full ~10k+ PubChem mass window with a fast model and then a forward-simulation model on the top few hundred, on NP data or timsTOF.
- The shortlist size and stage-1 Recall@K of the two-stage audit were not available from the abstract.

## 4. Analog search then edit (MS2Query, ModiFinder, class-guided, networking)

### Takeaway
Analog search finds a "reliable analog" for only ~35% of spectra (MS2Query, mean Tanimoto 0.63 at that threshold). ModiFinder localizes a modification site by peak-shift alignment against a known analog, giving per-atom heatmaps, but no headline site-accuracy number could be retrieved. In the literature, site localization stays the weak link, which matches our own 30%-found-but-wrong-isomer result.

### Cited Findings
- MS2Query finds reliable analogs for 35% of spectra at score threshold 0.633 (average Tanimoto 0.63). It uses a random-forest reranker over 5 features. — [Nat. Commun. 2023, PMC10060387](https://pmc.ncbi.nlm.nih.gov/articles/PMC10060387)
- ModiFinder aligns MS/MS peaks between a known molecule and its single-modification analog. It uses peaks shifted by the modification mass to score each atom as a candidate site. Evaluation used single-modification pairs from four reference libraries against random and oracle baselines, with a proximity metric. A Python package (pip `modifinder`) and a GNPS2 web tool are available. — [bioRxiv 2024.02.17.580849](https://www.biorxiv.org/content/10.1101/2024.02.17.580849.full.pdf); [PyPI](https://pypi.org/project/modifinder/); [GNPS2 docs](https://wang-bioinformatics-lab.github.io/GNPS2_Documentation/modifinder)
- MADGEN conditions generation on a retrieved scaffold: 12.4% top-10 with an oracle scaffold, 1.54% with its own retriever. This shows that analog/scaffold retrieval quality dominates the outcome. — [MDPI Molecules review 2026](https://www.mdpi.com/1420-3049/31/5/769)
- Molecular-networking topology plus structural-similarity fingerprinting is used to annotate NP compound families. — [PMC9852437](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9852437/)

### Inferences
- ModiFinder can be used offline as a **site-isomer reranking feature** on our existing edit generator, since it needs only the analog's SMILES and spectrum plus the query spectrum, all CPU. Its likely failure mode is a modification with no shifted fragments, such as an O-glycoside lost as a neutral. In those cases, spread the site isomers across slots rather than picking one.
- The MADGEN oracle-vs-retrieved gap (12.4% vs 1.54%) mirrors our case. The anchor (analog) is usually right and the edit is the hard part, so methods that hedge over edit sites should beat methods that commit to one.

### Gaps
- ModiFinder's quantitative site accuracy (top-1 atom, proximity) was not retrievable: the bioRxiv and NSF full texts returned 403 or gave no numbers.
- No numbers were found for Mass2SMILES, MolNetEnhancer or Network Annotation Propagation in 2024-2026, or for SIRIUS/CANOPUS class-guided generation (e.g., MSNovelist inside SIRIUS) on NP benchmarks.
- No CASMI 2022 per-team results on generated (out-of-database) structures were found in this pass.
