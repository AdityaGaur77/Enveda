# Modification site localization for structural analogs from MS/MS (2020-2026)

Scope: methods that use an analog's MS/MS plus a known parent's structure and spectrum (shifted vs unshifted fragment peaks) to choose the attachment atom. Related question: how well forward fragmentation simulators rank positional (regio) isomers. Researched 2026-12-10. Primary sources: the ModiFinder JASMS 2024 full text (NSF PAR PDF, read in full), the Multi-Spectrum ModiFinder JASMS 2025 paper (PMC), the ICEBERG arXiv paper, the MARASON ICML 2025 abstract, the ModiFinder_base GitHub README, and the SIMILE Nat Commun 2022 abstract. Anything I could not check in a primary source is marked UNVERIFIED.

## ModiFinder (Shahneh, Wang lab UCR): method, inputs, accuracy, code

### Takeaway
ModiFinder needs three inputs: the parent SMILES, the parent MS/MS and the analog MS/MS. It labels parent peaks with substructures (MAGMa-style combinatorial fragmentation, depth 2, 40 ppm) and aligns the two spectra with the GNPS modified-cosine alignment. Atoms in substructures of shifted peaks gain score and atoms in unshifted peaks lose score. On 8,033 library pairs it beats random baselines. Its headline metric is a soft "Average-distance" score (0.625 refined, 0.652 oracle upper bound), not top-1 accuracy. The method also caps out early: even with the true site given (oracle), the score is far from perfect, because there are too few shifted peaks and substructure annotations are ambiguous.

### Cited Findings
**Paper and status**
- Paper: Zare Shahneh M.R., Strobel M., Vitale G.A., Geibel C., El Abiead Y., Garg N., Wagner B., Forchhammer K., Aron A., Phelan V.V., Petras D., Wang M. "ModiFinder: Tandem Mass Spectral Alignment Enables Structural Modification Site Localization." J. Am. Soc. Mass Spectrom. 2024, 35, 2564–2578, doi 10.1021/jasms.4c00061. bioRxiv preprint 2024.02.17.580849. — [NSF PAR full text](https://par.nsf.gov/servlets/purl/10569079); [bioRxiv](https://www.biorxiv.org/content/10.1101/2024.02.17.580849.full.pdf)

**Inputs**
- Required: known structure (S-known), known spectrum (MS2-known) and unknown spectrum (MS2-unknown). Helper spectra are optional. — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)
- The README's Python API takes, for each compound, a spectrum as [[mz, intensity], ...], precursor m/z, charge, adduct and SMILES. The SMILES is optional for the modified compound. Helper compounds are optional. — [GitHub ModiFinder_base](https://github.com/Wang-Bioinformatics-Lab/ModiFinder_base)

**Preprocessing and alignment**
- Peaks below 1% of the base peak are dropped and the spectrum is L2-normalized. The alignment is GNPS modified-cosine style: a bipartite graph whose edges are either unshifted (same m/z) or shifted (offset by the precursor mass difference), weighted by the product of intensities and matched greedily. The tolerance is 40 ppm. — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)

**Peak annotation**
- MAGMa-style combinatorial fragmentation of S-known. Each heavy atom is removed in turn, recursively, breadth-first, to a maximum depth of 2 (the default). Substructures are stored as atom bitstrings. Hydrogen shifts are allowed, but heavy-atom rearrangements are not supported. A substructure is assigned to a peak when its m/z is within 40 ppm. — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)

**Refinements**
- Formula refinement: SIRIUS 5.6.3 fragmentation-tree formulas (run only for precursors ≤500 Da) or BUDDY `assign_subformula` remove substructures whose formula disagrees. The gain was minimal: ambiguity fell by only 0.11 (SIRIUS) and 0.01 (BUDDY). — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)
- Helper refinement: helpers are library compounds that differ from S-known by one known modification site, with the same adduct and instrument. Each helper is aligned to MS2-known. For each shifted peak, the method drops any MS2-known substructure that does not contain that helper's known modification site. To avoid leakage, helpers within 0.5 Da of the unknown's precursor are excluded. This was the largest real gain: ambiguity fell by 1.37 (the oracle cuts it by 1.94). — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)

**Scoring**
- Each matched peak i gives atom j a contribution θ_ij: summed over the substructures σ assigned to peak i, 1/(|S_i|·|σ|)·1{j∈σ}.
- Each peak gets an entropy-based "clarity" weight C_i.
- Ω_j = Σ_shifted C_i·θ_ij − Σ_unshifted C_i·θ_ij.
- Post-processing: normalize so the maximum is 1, set values below 0.5 to 0, raise to the power 4, then renormalize to sum 1. — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)
- The scoring assumes exactly one modification site. The authors name SIMILE alignment as the route to multiple modifications. — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)

**Benchmark data**
- Pairs come from four GNPS-hosted libraries: GNPS-MSMLS, NIH-NATURALPRODUCTSLIBRARY_ROUND2_POSITIVE, NIH-SMALLMOLECULEPHARMACOLOGICALLYACTIVE and BERKELEY-LAB. Filters: [M+H]+ only, same instrument, precursor <2000 Da, mass difference <50% of the smaller precursor, and exactly one modification site (checked with RDKit GetSubstructMatch).
- 12,909 pairs passed. 8,033 (62%) had at least one shifted peak explainable by a parent substructure, and that subset is what was scored.
- The pairs, helpers, CFM-ID permutations and SIRIUS outputs are on Zenodo record 10674462. — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)

**Metric**
- The main metric is "Average-distance" (called the "Evaluation Score"): Σ_i p_i·e^(−d_iγ/Φ). Here d_iγ is the graph distance from atom i to the true site γ and Φ is the molecular graph diameter. It rewards probability mass near the true site and penalizes diffuse predictions.
- The authors explicitly rejected "Is-max" (whether the top-scored atom is the true site) as the main metric, because a uniform prediction games it. Is-max, Proximity and Sorted-rank results are in the SI only (SI Note 1). I did not see the SI numbers. — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)

**Results (Average-distance)**
- MF-N (basic) 0.603, MF-R (refined) 0.625, MF-O (oracle) 0.652.
- MF-R beats random choice and random-distribution baselines by +0.181 and +0.180, and wins on 81% and 80% of pairs. The oracle wins on 85% of pairs, by +0.208 and +0.207.
- The gap is largest in lib4 (Berkeley Lab), which is the bulk of the data and may bias the averages. — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)

**CFM-ID baseline (key for our pipeline)**
- This baseline is close to what our pipeline does. It enumerates the known modification at every valid atom of the parent, predicts each regio-isomer's spectrum with CFM-ID 4.0 ([M+H]+ model, prob_thresh 0.001, run from the Docker image) and uses cosine to the observed analog spectrum as the per-atom likelihood.
- It scored WORSE than random on Average-distance, and MF-R beat it by +0.266. The stated reason: "when simulating all regio-isomers, the resulting simulated MS/MS spectra were highly similar," which gives nearly uniform likelihoods.
- It scored "relatively higher" on Is-max (exact number only in the SI). — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)

**What drives performance**
- Performance rises with the number of annotated shifted peaks. This holds for both MF-R and the oracle.
- Deeper fragmentation (depth 3–4) annotates 19% more shifted peaks and helps the oracle, but it adds ambiguity and makes MF-R worse, so depth 2 is the default.
- Manual analysis of failures: most cases where MF-R did not beat random had too few shifted peaks or incomplete in-silico explanation of the peaks. — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)

**Stated limitations**
- Only one modification can be localized.
- Even the oracle is not perfect, because results are bounded by the number of shifted peaks and by fragmentation.
- It struggles with 2D-symmetric molecules (SI Note 2).
- MAGMa cannot handle heavy-atom rearrangements.
- Expert manual substructure picks in the web UI can approach or exceed the oracle. In the Kirromycin/Goldinodox example the score went from 0.86 to 0.93. — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)

**Code and license**
- Standalone code: GitHub Wang-Bioinformatics-Lab/ModiFinder_base.
- Web UI: mshahneh/ModiFinder_dash.
- High-throughput workflow: highThroughputModiFinder_workflow.
- Docs: wang-bioinformatics-lab.github.io/ModiFinder_base. — [GNPS2 docs](https://wang-bioinformatics-lab.github.io/GNPS2_Documentation/modifinder); [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)
- License: "Academic Software License © 2024 UCR". Academic and nonprofit use only; commercial users must contact the authors. The pip package `modifinder` is on PyPI with beta versions such as 1.4.4b0. — [GitHub ModiFinder_base](https://github.com/Wang-Bioinformatics-Lab/ModiFinder_base); [PyPI](https://pypi.org/project/modifinder/)

**Multi-Spectrum ModiFinder (follow-up)**
- Paper: Zare Shahneh, Pyke, Rennie, Wang, JASMS 2025, 36(5):999–1007.
- Method: combines collision energies (10, 20 and 40 V) and polarities ([M+H]+ and [M−H]−) by peak merging or by entropy-weighted ensembling of per-atom predictions.
- Data: Agilent METLIN and Applied Markets libraries. 2,150 "data-rich" compounds with 539 + 170 pairs. The paper reports pair totals inconsistently (683 appears in one caption).
- Results:
  - 20 V gave the best Average-distance.
  - Ensembling improved Is-Max by up to 75% (relative) over single energies, and merging by up to 60%. Neither improved Average-distance.
  - Combining polarities raised the count of pairs that beat random from 599 (positive) and 588 (negative) to 632. Unanswered pairs fell 15% (from 125 and 208 to 106).
  - The authors conclude more spectra mainly extend coverage, and larger gains need different fragmentation mechanisms.
- Data access: the Agilent data is available only on request. — [PMC12227169](https://pmc.ncbi.nlm.nih.gov/articles/PMC12227169)

### Inferences
- ModiFinder's input matches our case directly: a known parent structure, a parent spectrum (library or reference) and the analog spectrum. Its per-atom score can rerank our ~14 site isomers per target: score each candidate by the ModiFinder likelihood at its attachment atom, or by the atom's graph distance to high-likelihood atoms.
- The paper's CFM-ID result is a direct warning for our current approach. Forward simulation of all regio-isomers followed by cosine gives near-uniform scores. That matches our ~12/64 correct-site rate. The evidence that differs is which experimental parent peaks shift and which do not, and our neural scorers do not use it explicitly.
- Expect limited top-1 gains. No top-1 (Is-max) number appears in the main text. An oracle Average-distance of 0.652 implies substantial mass off the true atom, even with perfect annotation disambiguation.
- It is useful mainly when the parent spectrum has several shifted fragments that split the molecule: aglycone vs sugar, two ring systems. Typical failures are single-ring aromatic hydroxylation or methylation, where no fragment separates the candidate positions.
- Offline and CPU: the algorithm itself (alignment, combinatorial fragmentation, scoring) is pure Python and RDKit and should run on CPU. Helper refinement and SIRIUS are optional. UNVERIFIED: I did not see the package's dependency list or whether any default path fetches GNPS USIs over the network. Check pyproject.toml before putting it in a Kaggle kernel.
- License risk: academic or nonprofit only. Using it in a competition entry by a sponsored company is a grey area. Reimplementing the published scoring is about 100 lines.

### Gaps
- Is-max, Proximity and Sorted-rank numbers (SI Note 1, SI Figure SI-2) were not read. No top-1 site accuracy for ModiFinder is given in the main text.
- Runtime per pair is not reported in the main text.
- No breakdown by modification type (OH vs OMe vs glycoside vs acyl) in either paper.
- I could not read the PyPI page (JS-blocked), so I could not confirm the release date or dependencies.
- No independent benchmark (outside the Wang lab) of ModiFinder was found.

## Other site-localization or analog-propagation methods, and any measured top-1 among positional isomers

### Takeaway
Besides ModiFinder, I found no published small-molecule tool with measured site-localization accuracy. SIMILE (alignment that tolerates multiple modifications), FBMN, MolNetEnhancer, MS2Query and Spec2Vec find analogs; they do not localize the site. VarQuest and DEREPLICATOR+ identify modified peptidic NPs, but I found no site-localization accuracy for them. Mass-MetaSite (drug metabolites) reports about 80% top-1 whole-structure ranking on 34 compounds (UNVERIFIED detail). Narrow class-specific classifiers can reach high accuracy; for example, a ViT for flavonoid glycosylation position reports F1 of 0.72–0.92 per position.

### Cited Findings
- **SIMILE** (Treen, Wang, Xing, Louie, Huan, Dorrestein, Northen, Bowen, Nat Commun 2022, 13:2510) aligns MS/MS pairs using all pairwise m/z differences (Laplacian embedding plus substitution and gap scoring), with Monte Carlo permutation significance. It tolerates multiple delocalized structural differences, which cosine and modified cosine miss. It does alignment only and does not localize sites. — [PMC9076661](https://pmc.ncbi.nlm.nih.gov/articles/PMC9076661)
- **ModiFinder with SIMILE**: the ModiFinder authors name SIMILE as the alignment to plug in for multi-modification localization. — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)
- **VarQuest** (Gurevich et al., Nat Microbiol 2017, in NPDtools) is a modification-tolerant database search for peptidic NP variants. It found "an order of magnitude more" variants than previous efforts. I found no reported residue-level localization accuracy. — [PMC5951390](https://pmc.ncbi.nlm.nih.gov/articles/PMC5951390); [npdtools](https://www.github.com/ablab/npdtools)
- **Mass-MetaSite** combines CID spectra with site-of-metabolism prediction. In a human liver microsome study of 34 compounds, the correct metabolite structure was ranked first in about 80% of cases versus manual inspection. UNVERIFIED: this comes from a search-result summary, and I did not confirm which paper reports it. Commercial (Molecular Discovery). — [PubMed 20941759](https://pubmed.ncbi.nlm.nih.gov/20941759/) (attribution unconfirmed)
- **Flavonoid glycoside position classifier** (Plants 2024, 13(23):3401):
  - Model: a vision transformer that classifies sugar position as multi-label 3-O / 7-O / 6-C / 8-C / 4′-O.
  - Data: 17,615 manually labeled GNPS spectra; test n=1,745.
  - Accuracy: 84.7% overall (definition unstated). Per-position F1: 3-O 0.922, 6-C 0.893, 7-O 0.899, 8-C 0.720, 4′-O 0.760.
  - External standards were run on a Waters Xevo G2 QTOF at 20 eV.
  - Code: GitHub ChungmaruQ/Vit_Flavonoid; weights on Zenodo 13208825. — [PMC11644359](https://pmc.ncbi.nlm.nih.gov/articles/PMC11644359/)
- **IDSL_MINT** reportedly trains a flavonoid model that classifies substitution patterns (3-O, 6-C, 7-O, 8-C, 4′-O) at over 80% training accuracy. UNVERIFIED: from a search-result summary only. — [search hit, ResearchGate](https://www.researchgate.net/publication/386431649_Determination_of_Flavonoid_Glycoside_Isomers_Using_Vision_Transformer_and_Tandem_Mass_Spectrometry)
- **Drug-metabolism literature**: positional isomers often have very similar retention times and MS/MS spectra, and placing aromatic oxidation is a "commonly encountered challenge". Infrared ion spectroscopy has been proposed as a complement. UNVERIFIED wording, from search-result summaries. — [RSC Analyst 2020](https://pubs.rsc.org/en/content/articlepdf/2020/an/d0an01119c)

### Inferences
- Combining ModiFinder-style shift evidence with a class prior is the cheapest plausible lever: glycosides prefer 3-O/7-O on flavonols, and methylation prefers phenolic O. The flavonoid ViT shows that position labels are learnable within one chemical class, but per-class models do not generalize.
- FBMN, MolNetEnhancer, MS2Query and Spec2Vec tell you which parent to use. They add no localization information, so they belong upstream of the site step.

### Gaps
- No measured site-localization accuracy found for MS2Query, Spec2Vec, MolNetEnhancer, FBMN propagation, DEREPLICATOR+ or VarQuest.
- No 2025–2026 non-Wang-lab small-molecule site-localization method was found. The searches surfaced only ModiFinder and its follow-up.

## Forward simulators (CFM-ID 4, ICEBERG, SCARF, MassFormer, 3DMolMS, FraGNNet, MARASON) on positional isomers

### Takeaway
No benchmark I found isolates regio-isomers. The closest settings are retrieval among the 49 most Tanimoto-similar same-formula PubChem decoys (ICEBERG and ms-pred). There, top-1 is about 19–29% for the best models (ICEBERG 0.189 on NIST20 and 0.290 on NPLIB1), and MARASON raises NIST20 to about 28%. The ModiFinder paper gives the only direct regio-isomer evidence: CFM-ID 4 spectra of all site isomers were nearly identical, and the resulting localization was worse than random on a distance-weighted metric.

### Cited Findings
**ICEBERG retrieval benchmark**
- Setup: up to 49 PubChem isomer decoys (same formula, highest Tanimoto to the truth) plus the true molecule, ranked by predicted-spectrum similarity. Random split only.

| Data set | Top-1 | Top-10 |
|---|---|---|
| NIST20 | ICEBERG 0.189, MassFormer 0.191, SCARF 0.187, NEIMS-GNN 0.175, 3DMolMS 0.055, random 0.026 | ICEBERG 0.770, MassFormer 0.716 |
| NPLIB1 | ICEBERG 0.290, MassFormer 0.198, NEIMS-FFN 0.195, SCARF 0.135, 3DMolMS 0.087, random 0.033 | ICEBERG 0.764 |

- CASMI22 (all PubChem formula isomers, about 1,784 candidates): ICEBERG 12.9%, CFM-ID 8.6% (smaller custom database), MassFormer 7.6%.
- The paper gives no regio or stereo isomer analysis. It notes that earlier models "struggled ... to differentiate structurally similar isomers." — [arXiv 2304.13136](https://arxiv.org/html/2304.13136v2)

**MARASON**
- Wang, Wang, Manjrekar, Coley, ICML 2025. ICEBERG plus a retrieved reference molecule's spectrum, with neural graph matching of fragmentation DAGs.
- NIST20 top-1 retrieval: 28% (arXiv v2; the ICML abstract says 27%) vs 19% for ICEBERG.
- Naive retrieval augmentation hurts; the alignment step is what helps.
- Code: coleygroup/ms-pred. — [arXiv 2502.17874](https://arxiv.org/html/2502.17874v1); [ICML 2025](https://icml.cc/virtual/2025/poster/44092)

**CFM-ID**
- ModiFinder's CFM-ID 4.0 permutation baseline (all attachment atoms, cosine to the observed spectrum) was worse than random choice and random distribution on Average-distance, because regio-isomer spectra were "highly similar". It was better on Is-max (number in the SI only). — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)
- In the original CFM paper, the top candidate had the correct formula in over 88% of cases, so the residual errors are mostly isomer confusion. — [arXiv 1312.0264](https://arxiv.org/pdf/1312.0264)
- CASMI 2016 automatic category: MetFragCL best stand-alone, CFM-ID 14% correct. Consensus with database and spectral-library boosting reaches 93% top-1, but the boosting supplies that gain, not fragmentation. — [J Cheminform 2017](https://link.springer.com/article/10.1186/s13321-017-0219-x)

### Inferences
- Retrieval top-1 against 49 similar isomers (19–29%) is an optimistic proxy for site isomers. Same-scaffold positional isomers are harder decoys than Tanimoto-nearest PubChem isomers. Our measured ~12/64 (19%) correct site, with a median of 14 isomers, is in line with these models' ceiling.
- MARASON's mechanism is the most relevant forward-model idea for us: condition prediction on the parent's real spectrum through fragment matching. ModiFinder does the same thing heuristically and without training. A hybrid score is plausible: ModiFinder atom likelihood plus forward-model cosine. UNTESTED: neither paper evaluates this combination.

### Gaps
- No published benchmark isolates regio or positional isomers for CFM-ID 4, ICEBERG, SCARF, MassFormer, 3DMolMS, FraGNNet or MARASON. FraGNNet's isomer retrieval numbers were not checked.
- MassSpecGym's retrieval candidates (same mass or formula, up to 256) are not regio-specific. Its numbers were not re-read for this note.
- The bioRxiv 2025.05.28.656653 paper ("Neural Spectral Prediction for Structure Elucidation") could not be fetched (HTTP 403). It may contain close-analog ranking experiments.

## Which modification types can be localized from CID spectra

### Takeaway
Localization works when the modification lands on a part that CID cleaves off as a separate fragment. Glycoside O-/C-position and attachment to aglycone vs side chain are generally learnable, and amine head-group vs lipid tail was resolved in the ModiFinder example. It fails for substituent position within a single aromatic ring (aromatic hydroxylation or methylation). The type-specific evidence is mostly qualitative. Neither ModiFinder paper breaks accuracy down by modification type.

### Cited Findings
- ModiFinder localization is bounded by the number of shifted peaks and by substructure ambiguity. Symmetric molecules are a known failure mode. — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)
- ModiFinder example: in an N-acyl amino acid unknown related to Thr-C12:1 and Glu-C16:1, it localized the change to the amine head group or the lipid tail, which led to the annotation Glu-C12:1. — [NSF PAR](https://par.nsf.gov/servlets/purl/10569079)
- Flavonoid glycosides: sugar position (3-O, 7-O, 6-C, 8-C, 4′-O) is classifiable from 20 eV QTOF CID with F1 0.72–0.92. C-glycoside 6-C vs 8-C discrimination by CAD is established in earlier literature. — [PMC11644359](https://pmc.ncbi.nlm.nih.gov/articles/PMC11644359/)
- Aromatic oxidation-site assignment is a recognized hard case for MS/MS in drug-metabolite ID, and positional isomers give near-identical spectra. UNVERIFIED wording from search summaries. — [RSC Analyst 2020](https://pubs.rsc.org/en/content/articlepdf/2020/an/d0an01119c)
- Higher collision energy (40 V vs 10 V) let ModiFinder localize 165 more compounds, but extra peaks also add ambiguity. Negative mode is weaker than positive. — [PMC12227169](https://pmc.ncbi.nlm.nih.gov/articles/PMC12227169)

### Inferences
- For our derivative types, the expected localizability ranking is:
  1. Glycosylation or acylation on a different ring or moiety (good; the sugar or acyl and the aglycone fragments shift differently).
  2. O-methylation or hydroxylation on a different ring system of polycyclic NPs (moderate; this holds if, for flavonoids, RDA-type A/B ring fragments exist).
  3. Position within the same aromatic ring, or CH2 homologation within a chain (poor; no fragment separates the candidates).
- A practical policy follows: apply shift-based reranking only when at least one shifted and one unshifted parent fragment both have unambiguous substructure assignments. Otherwise fall back to chemistry priors (common biosynthetic sites).
- timsTOF CID spectra at typical CE should behave like the QTOF data in these studies. No timsTOF-specific localization study was found.

### Gaps
- No quantitative per-modification-type localization accuracy found for any method.
- No timsTOF-specific site-localization data was found.
