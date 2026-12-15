# Past CASMI winners and isomer-ranking papers: small rank-1 decision rules

Written 2026-12-12. Read only; nothing was downloaded. Sources that blocked fetch: casmi-contest.org (expired TLS cert), web.archive.org, fiehnlab.ucdavis.edu (403), bioRxiv (403), nature.com (login), core.ac.uk (403). The Europe PMC full-text API worked and is used for PMC papers below.

Not repeated here (already in other notes): the CASMI 2016/2017 winner tables, the Ruttkies 0.426/0.221/0.353 weights and MoNA leakage (`Natural product MS2 rank one methods/casmi_winners.md`); MS-AGG, MVP consensus spectrum, the MassSpecGym formula-bonus leaderboard, FraGNNet, DreaMS, MIST/MIST-CF, GLACIER (`CASMI26 rank one boost ideas/literature_rerank_fusion.md`, `CASMI26 final week board levers/methods_2025_2026.md`). The Blaženović held-out finding (equal-vote consensus of in-silico tools loses to the best single tool on the 208 challenge set) is also in `testtime_tricks.md`.

## Q1. Which features decided rank 1 for CASMI winners, and how much did each add?

### Takeaway
In every CASMI from 2016 to 2017, rank 1 was decided by a database or literature prior added to one fragmentation score. The fragmenter alone gave 10-25% top-1 and the prior took it to 70-90%. That only held while the test compounds were well-known. On the 2017 natural-product-heavy set, the same prior **reduced** top-5. The one large gain that did not come from a prior was a statistical peak-to-substructure term learned from library spectra (MetFrag 2.4.5, 5 to 21 top-1 on 87 leak-free spectra).

### Cited Findings
- **Database-presence boosting (Blaženović 2017, CASMI 2016 data).** Primary sort key: the number of in-silico tools that rank the candidate (0-4). Secondary key: S = Σ rank_A / ω_A, where ω_A is tool A's top-10 precision. Final Cat-3 score: consensus rank + DB presence + 2×DB(STOFF-IDENT) + 4×[library dot score > 400]. Ties go to the higher in-silico rank. — [Blaženović et al., J Cheminform 2017, Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5445034/fullTextXML)
  - Training set (312), top-1: MetFragCL 52 → +DB 238 → +DB+MS/MS 288 (92.3%). CFM-ID 48 → 236 → 287. The DB term alone added about +186 top-1, and the library term added about +50 more.
  - "ID-sorted" (lower ChemSpider ID ranks higher) **alone**: 143/312 top-1 (45.8%). ID-sorted + DB + MS/MS: 286.
  - Challenge set (208): CFM-ID + ID_sorted + DB + MS/MS voting 181 top-1 (87.0%). In-silico only: MetFrag 53 (25.5%), CFM-ID 29, MAGMa+ 28, MS-FINDER 23. Voting MetFrag+CFM-ID with no prior: 47, which is **below** MetFrag alone (53).
  - The DB list was the MS-FINDER local set of 13 metabolome DBs (HMDB, ChEBI, DrugBank, FooDB, KNApSAcK, PlantCyc, UNPD, YMDB, ...) plus STOFF-IDENT, about 220k entries.
- **CASMI 2016 overview: metadata alone.** ChemSpider refs alone 143/208 top-1, lowest CSID alone 113, MoNA 70, RT 1, the equal-weight combination of six MS/MS tools 82, and MS/MS+RT+Refs 164. Ties were scored as the average rank of the tied group, then rounded up. Stereoisomers were collapsed by keeping the highest-scoring candidate per InChIKey first block. Team Dührkop broke ties randomly. — [Schymanski et al. 2017, Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5368104/fullTextXML)
- **CFM-ID 3.0 re-ranking rule.** S = 0.6·S_spec + 0.1·S_class + 0.3·S_ref, each term divided by its maximum in the candidate list and the weights summing to 1, chosen by grid search. S_class is a ClassyFire term: the number of the candidate's chemical categories relative to the pool of classes across all candidates, added "to help re-rank or cluster structurally similar molecules closer together". Two guards: (1) if spectral similarity > 95%, use S_spec only and ignore citations and class; (2) citation counts are capped at 156 (= 2 × the mean citation count). CASMI 2016 Cat 3: 149/208 top-1, against 123 for CFM-ID 2.0-2019 and 146 for MS-FINDER. No per-term ablation is given, so the gain cannot be split between the scoring change and the new lipid rules. — [Djoumbou-Feunang et al., Metabolites 2019, Europe PMC §4.5](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6523630/fullTextXML)
- **EPA re-run of five CASMI years (McEachran 2020).** Score = normalised CompTox Data Source Count + normalised CFM-ID cosine, the cosine being **summed over the 10/20/40 eV predictions** (max 3.0), 0.02 Da peak tolerance, equal weights. Of the four metadata terms tested, only Data Source Count was kept; adding PubChem counts "also resulted in worse performance". Top-1: CASMI 2014 9 → 20; 2016 challenge combined 152/208 (73%). **CASMI 2017 top-5 went down from 144 (CFM-ID only) to 130 when metadata was added.** — [McEachran et al., Metabolites 2020](https://www.mdpi.com/2218-1989/10/6/260)
- **MetFrag 2.2 relaunch.** Each term is divided by its list maximum, then combined as a weighted sum. MetFrag + CFM-ID with ω = 0.67/0.33 (best of 100 random simplex draws): PubChem top-1 30 → 61-62 of 473. With RT + references: 420/473 (ChemSpider) and 336/473 (PubChem). PubChem refs used patents + PubMed with equal weights (a1 = a2 = 1). Expected rank with random tie-breaking gave MetFrag 124 top-1, against 105 for the pessimistic rank: tied scores alone move about 4% of top-1. — [Ruttkies et al., J Cheminform 2016, Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC4732001/fullTextXML)
- **MetFrag 2.4.5 statistical annotation terms (Ruttkies 2019).** S = ω1·S_MetFrag + ω2·S_peak + ω3·S_loss. S_peak and S_loss are Bayesian probabilities P(fragment fingerprint | peak m/z bin) and P(loss fingerprint | loss bin), learned from the correct candidates of training spectra (MACCS fingerprints of fragments, ppm-scaled m/z bins, tiny pseudo-counts α ≈ 1e-4). Weights selected for positive mode: 0.378 / **0.488** / 0.134; for negative mode: 0.413 / 0.398 / 0.189. The peak term has the largest weight. Training data: the 312 CASMI training spectra plus 5,622 MoNA/GNPS spectra, 70:30 split by InChIKey, repeated over 10 splits. On the 87 CASMI 2016 challenges that no participant had trained on: **top-1 5 → 21**, top-10 39 → 55. CSI:IOKR (the official Cat 2 winner) got 16 top-1 on the same 87. — [Ruttkies et al., BMC Bioinformatics 2019, Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6612146/fullTextXML)
- **Domain-topic prior beats generic popularity (PubChemLite).** On an agrochemical subset, PubChemLite literature + patent scores gave 70% top-1 (58% on full PubChem). Adding a topic-specific "agrochemical" annotation score raised it to 79.2%, the largest single-term step the paper reports. Across the full benchmark, annotation terms alone gave about 70-73% top-1, and adding MS/MS gave about 79-83%. — [Schymanski et al., J Cheminform 2021, Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7938590/fullTextXML)
- **Restricting to a biomolecule DB (SIRIUS 4 / CSI:FingerID).** For novel structures (excluded from training) in positive mode, top-1 is 37.8% in PubChem against 71.7% in a biomolecule DB of about 0.5M structures. Candidates with identical predicted fingerprints are counted as "ambiguously correct" (40.2% positive), so fingerprint scorers cannot separate some same-formula isomers at all. — [Jena blog, "How good is the new SIRIUS? (update)"](https://bio.informatik.uni-jena.de/?p=7095)
- **CASMI 2022 (raw LC-MS, 500 compounds).** 2D-structure results from the search snippet: Dührkop group 57/222 priority (26%) and 64/219 bonus (29%); Nikolic_KUCA 21/55 (38%), attempting fewer challenges. No method write-up or winner paper was found. — [Fiehn lab CASMI 2022 results (snippet; page 403)](https://fiehnlab.ucdavis.edu/casmi/casmi-2022-results)
- No CASMI 2024 or 2025 contest results were found. — [search, 12-12](https://fiehnlab.ucdavis.edu/casmi/casmi-faq)

### Inferences
- Our LB result for the popularity prior (dev +, LB slightly −) matches McEachran's 2017 finding: generic popularity helps when the test molecules are famous and hurts on natural-product or novel sets. The literature does not support pushing a generic count harder.
- The two prior-shaping rules that are cheap and not yet in our stack are CFM-ID 3.0's **cap** (clip the prior at 2× its mean, so one blockbuster isomer cannot win on citations alone) and its **skip** (turn the prior off when the spectral evidence is already decisive).
- MetFrag 2.4.5's peak-annotation term is the only CASMI-era trick with a big leak-free gain that is not a prior (5 → 21 top-1). It needs only training spectra with known structures (train.parquet). Unlike our neural scorers, it is a transparent count table P(substructure fingerprint | m/z bin) and should have different errors.

### Gaps
- Per-term ablations for CFM-ID 3.0 and PubChemLite (Ref versus Pat) sit in figures and supplements that could not be read.
- No CASMI 2022 method paper was found.

## Q2. Tie-break rules among near-identical isomers

### Takeaway
The tie-breaks that are documented, in order of evidence: (1) the older / lower database ID wins, which beat the combined MS/MS fragmenters in CASMI 2016; (2) the candidate present in more curated databases wins (Allen +10 per DB; Blaženović DB presence; EPA data-source count); (3) chemical-class consistency with the rest of the high-scoring candidates (CFM-ID 3.0, weight 0.1); (4) taxonomic closeness to the source organism, which is large but needs organism metadata that CASMI26 does not provide.

### Cited Findings
- Lowest ChemSpider ID alone: 113/208 top-1 in CASMI 2016, which "still outperformed the combined fragmenters" (82). — [Schymanski 2017](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5368104/fullTextXML). ID-sorted alone: 143/312 on training. — [Blaženović 2017](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5445034/fullTextXML)
- Allen's DB_SCORE: +10 per membership in HMDB / ChEBI / FooDB / DrugBank / a local plant DB, added to the CFM score. It finished second in Cat 3. — [Schymanski 2017](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5368104/fullTextXML)
- CFM-ID 3.0 class term (0.1 weight); when candidates tie, the most frequent class among the top-scoring candidates is used. — [CFM-ID 3.0](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6523630/fullTextXML)
- Taxonomically informed scoring: normalise the tool score to [0,1], then add 0.81 (same family), 1.62 (same genus) or 2.55 (same species), with weights found by Bayesian optimisation. Top-1: ISDB-DNP 214 → 1,510; SIRIUS 975 → 1,508; MS-Finder 180 → 546; all three combined 52.7% → 84.8%. — [Rutz et al., Front Plant Sci 2019, Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6824209/fullTextXML)
- The PubChemLite paper's Table 1 shows that three same-formula isomers can differ by orders of magnitude in PubMed and patent counts. That is why literature priors dominate isomer ties. — [PubChemLite 2021](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7938590/fullTextXML)

### Inferences
- "Lowest PubChem CID" is a free, different-shaped popularity signal: age of registration rather than count of mentions. It is worth one dev check as a **tie-break only** (applied when the fused margin is below a small epsilon), not as a fused term, given the LB reaction to the count prior.
- A "curated-DB membership count" (COCONUT, LOTUS, NPAtlas, ChEBI, HMDB, KNApSAcK) acts like Allen's and EPA's rule. It is topic-specific to natural products, which PubChemLite suggests generalises better than raw PubMed counts. It overlaps with the public NP-likeness prior (+0.004), so check the correlation first.

### Gaps
- No paper measures tie-break rules only on near-tied same-formula pairs.

## Q3. Agreement across multiple spectra (adducts, collision energies) of the same compound

### Takeaway
Little direct evidence exists. What there is points to: score each CE and **sum** (EPA/CFM-ID), or build one consensus spectrum before scoring (MVP, already noted). Trust [M+H]+ spectra more than [M+Na]+/[M+K]+: structure accuracy roughly halves on sodium and potassium adducts. No paper tests "the candidate that wins on most of a molecule's spectra becomes rank 1".

### Cited Findings
- EPA/CFM-ID: cosine summed over the 10/20/40 eV predicted spectra. — [McEachran 2020](https://www.mdpi.com/2218-1989/10/6/260)
- Per-adduct top-5 structure accuracy (NIST, MSNovelist): [M+H]+ 0.80, [M+H−H2O]+ 0.55, [M+Na]+ 0.41, [M+K]+ 0.30, [M+H−2H2O]+ 0.32. Same-formula isomers: "only 66.7% accuracy for C20H32O3 isomers". — [Comparative analysis of formula and structure prediction, arXiv 2601.00941](https://arxiv.org/html/2601.00941v1)
- Sodiated precursors also fragment by charge migration, with weak fragments that simulators trained on protonated ions miss. — [Ludwig et al. 2021 reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_StudyingChargeMigrationFragmentation_reprint_2021.pdf)
- LC-MS2Struct (joint annotation of many features using retention order) improves MS2 scorers "by up to 106%", but needs RT and many co-measured features. — [Bach, Schymanski, Rousu, Nat Mach Intell 2022](https://orbilu.uni.lu/handle/10993/54236)
- ICEBERG 2.0 (Nature Methods 2026, "Neural Spectral Prediction for Structure Elucidation with Tandem Mass Spectrometry"): collision energy and polarity are inputs, with entropy weighting of low-intensity peaks and contrastive fine-tuning on similar decoys. Top-1: NIST20 [M+H]+ 40.0% vs 25.1% for v1.0; MassSpecGym 42%. The news coverage gives no ablation and no multi-spectrum rule. — [MIT News](https://news.mit.edu/2026/better-way-to-identify-unknown-molecules-1209); [Unite.AI summary](https://www.unite.ai/iceberg-2-0-improves-molecular-structure-ranking-from-mass-spectra/)

### Inferences
- For CASMI26 molecules with several spectra, fuse per-spectrum scores with an adduct weight (for example [M+H]+ 1.0, H2O-loss 0.7, Na/K 0.5) instead of a flat mean. Only the ratios come from the literature; tune the actual values on dev.

### Gaps
- No primary test of cross-adduct or cross-polarity agreement voting was found. The ICEBERG 2.0 full text and its bioRxiv preprint were blocked.

## Q4. 2025-2026 same-formula benchmarks

Already covered in `methods_2025_2026.md` and `literature_rerank_fusion.md`: MassSpecGym formula-bonus Hit@1 of ICEBERG about 36%, GLACIER 39.5%, MS-AGG LambdaMART about 47%, MVP consensus spectrum. Not checked again here.

New: selective prediction for retrieval (arXiv 2603.10950). "Retrieval-level total uncertainty" is the strongest rejection criterion, and first-order confidence measures are "strong baselines"; fingerprint-bit uncertainty is a poor proxy. Only the abstract could be read. — [arXiv 2603.10950](https://arxiv.org/abs/2603.10950)

## Rule list (rule | reported gain | data needed | source)

| # | Rule | Reported gain | Data | Source |
|---|---|---|---|---|
| 1 | Peak-to-substructure probability term P(fragment FP \| m/z bin), learned from training spectra, weight about 0.49 next to the fragmenter | top-1 5 → 21 of 87 leak-free CASMI 2016 (beats the IOKR winner's 16) | train spectra + structures, MACCS of fragments | [Ruttkies 2019](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6612146/fullTextXML) |
| 2 | Cap the prior at 2× its mean; drop the prior when spectral similarity > 0.95 | part of CFM-ID 3.0's 123 → 149 top-1 (not isolated) | existing prior + library/sim score | [CFM-ID 3.0](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6523630/fullTextXML) |
| 3 | Count curated-DB memberships (+1 or +10 each); add to the normalised fragmenter score | +186 top-1 of 312 (MetFrag); 2014 EPA 9 → 20 | DB membership flags | [Blaženović 2017](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5445034/fullTextXML); [McEachran 2020](https://www.mdpi.com/2218-1989/10/6/260) |
| 4 | Lowest database ID as tie-break | alone 113/208 top-1 (beat fused MS/MS, 82) | PubChem CID | [Schymanski 2017](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5368104/fullTextXML) |
| 5 | Topic-specific category prior instead of a generic count | 70 → 79.2% top-1 (agrochemical) | domain annotation flag (NP for us) | [PubChemLite 2021](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC7938590/fullTextXML) |
| 6 | Class-consistency term: the candidate's ClassyFire classes overlap the pool of top classes, weight 0.1 | not isolated | ClassyFire / NPClassifier of candidates | [CFM-ID 3.0](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6523630/fullTextXML) |
| 7 | Sum the simulator cosine over CEs; down-weight Na/K adduct spectra | EPA top-5 gains; Na/K about half the [M+H]+ accuracy | per-spectrum scores + adduct | [McEachran 2020](https://www.mdpi.com/2218-1989/10/6/260); [arXiv 2601.00941](https://arxiv.org/html/2601.00941v1) |
| 8 | Warning: equal-vote consensus of in-silico tools lost to the best single tool on the held-out set (47 vs 53) | negative | — | [Blaženović 2017](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC5445034/fullTextXML) |
| 9 | Warning: generic metadata on an NP/novel set, CASMI 2017 top-5 144 → 130 | negative | — | [McEachran 2020](https://www.mdpi.com/2218-1989/10/6/260) |
