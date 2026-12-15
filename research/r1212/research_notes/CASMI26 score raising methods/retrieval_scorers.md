# Spectrum-to-structure retrieval / re-ranking: state of the art 2024-2026 (for CASMI26)

Notation: "formula" = MassSpecGym bonus track (candidates share the true formula, i.e. isomer-only; closest to CASMI26 lists). "mass" = standard track (candidates within a mass window, many formulas). Hit@k in %, MCES@1 lower is better. Numbers are only comparable within one track AND one evaluation version (MassSpecGym v1.5 corrected canonicalization and metrics in late 2026; older papers used v1.0).

## Q1. MassSpecGym retrieval leaderboard 2025-2026: who is on top, with numbers

### Takeaway
On the isomer-only (formula) track, the best single scorers are forward simulators (GLACIER 39.5, ICEBERG 36.2 hit@1) and MIST trained with 4M simulated spectra (40.3-40.9); after SOUR test-time guidance MIST reaches 43.0. The best published number is a learned aggregator, MS-AGG, that fuses ICEBERG + FLARE + JESTR + 16 derived features: 46-47 hit@1 / 73 hit@5 / 88-89 hit@20 on formula pools. Every pure contrastive scorer (JESTR, MVP, FLARE, SpecBridge, DreaMS-based) is well below the forward simulators on isomer lists.

### Cited Findings
Formula track (isomers), corrected v1.5 evaluation, Liu et al. "MassSpecGym in the Wild", arXiv 2606.19624 (Oct 2026; Pluskal and Coley labs):
- Random 3.06 / 11.35 / 27.74, MCES 13.87 — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- Nearest neighbour (spectral library NN, with fallback) 13.13 / 26.56 / 44.30, MCES 12.45 — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- DeepSets 4.42 / 14.46 / 30.76; Fingerprint FFN 5.09 / 14.69 / 31.97; DeepSets+Fourier 6.56 / 16.46 / 33.46 — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- MIST (MassSpecGym version, no augmentation) 9.57 / 22.11 / 41.12, MCES 12.75 — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- JESTR 11.82 / 33.48 / 61.46, MCES 11.71 — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- MVP 13.96 / 36.88 / 68.12, MCES 10.36 — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- FLARE 22.66 / 50.00 / 75.15, MCES 9.00 — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- MIST 4M-aug (trained with 4M GLACIER-simulated spectra, leak-free) 40.31 / 58.87 / 73.02, MCES 7.62 — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- ICEBERG (forward-model retrieval, cosine of predicted vs observed) 36.18 / 60.70 / 78.83, MCES 6.61 — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- GLACIER (forward model, "mass spectrum prediction as object detection", Wang, Wang, Coley 2026, arXiv 2606.29161, built on ms-pred) 39.47 / 63.50 / 80.46, MCES 6.53 — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- Note: forward simulators have the best hit@5 / hit@20 and MCES of any single model; MIST-4M-aug wins only at hit@1. That is the profile that matters when the truth sits at ranks 2-25. — inferred from the same table [MSG in the Wild](https://arxiv.org/html/2606.19624v2)

SOUR (Liu, Manjrekar, Wang, Coley, arXiv 2612.12176, 7 Dec 2026), formula track:
- MIST No-aug 12.16 / 22.00 / 40.08; MIST 4M-aug 40.87 / 59.27 / 73.43, MCES 7.18; MIST-SOUR 43.04 / 64.09 / 77.74, MCES 5.83 — [SOUR](https://arxiv.org/html/2612.12176)
- MVP 13.96 -> MVP-SOUR 19.16 hit@1; FLARE 22.66 -> FLARE-SOUR 23.74 — [SOUR](https://arxiv.org/html/2612.12176)
- SOUR = use GLACIER to pull synthetic spectra near each unlabeled query, adapt the spectrum->fingerprint encoder to the query at test time, and iteratively revise candidates using simulated-vs-observed spectral agreement. Code stated at github.com/coleygroup/SOUR; weights and code license not stated on the page. — [SOUR](https://arxiv.org/html/2612.12176)

MS-AGG (Wang, Chen, Hassoun, Tufts, arXiv 2611.40614, 30 Nov 2026), learned aggregation:
- Formula pools (n=17,556): FLARE 22.66 / 50.00 / 75.15; ICEBERG 35.94 / 59.60 / 78.29 (MCES 6.48); JESTR 11.85 / 32.95 / 61.46. Linear pairwise ranker 46.25 / 72.57 / 89.24 (MCES 5.11); YetiRank 47.33 / 72.82 / 88.38; LambdaMART 46.98 / 73.07 / 88.21 (MCES 4.93) — [MS-AGG](https://arxiv.org/html/2611.40614)
- Mass pools: FLARE 24.72 / 46.72 / 65.78; ICEBERG 46.15 / 61.53 / 72.25; JESTR 9.14 / 24.34 / 44.29; MLP 54.66 / 75.77 / 88.44; YetiRank 54.26 / 76.05 / 89.09 — [MS-AGG](https://arxiv.org/html/2611.40614)
- Harder decoys (CLM-generated, MSG): ICEBERG 42.68 hit@1; linear pairwise 49.88 / 69.37 / 81.53 — [MS-AGG](https://arxiv.org/html/2611.40614)

Mass track (mass-window candidates; NOT comparable with isomer lists):
- MIST with MIST-CF top-1 predicted formula 32.14 / 45.32 / 60.92 (MCES 15.64); MIST with ground-truth formula 52.84 / 69.86 / 84.17; random 0.43 / 2.01 / 7.99; random restricted to the true formula 12.98 / 39.09 / 71.33 — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- MVP mass-track hit@1 35.99 (vs 13.96 on formula track); in MVP's baseline table JESTR 15.13 and ESP 10.71 (mass track, v1.0 evaluation) — [MVP, PMC12642559 / Anal. Chem. 2025](https://pubs.acs.org/doi/10.1021/acs.analchem.5c05675) via [search snippet](https://pmc.ncbi.nlm.nih.gov/articles/PMC12642559/)
- JESTR self-reported mass-track hit@1 15.62, "45.9% over ESP and 6.7% over MIST" (v1.0) — [JESTR arXiv 2411.14464](https://arxiv.org/pdf/2411.14464)
- The original MassSpecGym release (NeurIPS 2024) had best retrieval hit@1 of about 14.64% (mass track) — [MassSpecGym paper](https://arxiv.org/pdf/2410.23326) (number seen in a secondary search snippet, not in the fetched table)

Contrastive / embedding models (other benchmarks or metrics):
- SpecBridge (DreaMS encoder aligned to a frozen molecule embedding space) claims ~16.2% Recall@1 gain over GLMR on MassSpecGym; HF model repo YinkaiW/SpecBridge exists — [SpecBridge arXiv 2601.17204](https://arxiv.org/html/2601.17204v1), [HF](https://huggingface.co/YinkaiW/SpecBridge/blob/main/README.md)
- GLMR: contrastive retrieval + generative re-rank, also introduces MassRET-20k — [GLMR arXiv 2511.06259](https://arxiv.org/html/2511.06259v1)
- "Separability Is Not Alignability" (Musielinski et al., Oct 2026, CMU Auton Lab): DreaMS frozen-embedding MRR 0.227; end-to-end fresh encoder on real data MRR 0.232 / R@1 0.124 vs pretrained 0.243 / 0.128 (pretraining nearly irrelevant); adding simulated spectra of 5.9M molecules lifts MRR to 0.463 (MaxSim scoring) and 0.566 / R@1 0.425 with candidate-aware training. Code github.com/autonlab/msms-retrieval — [arXiv 2610.37979](https://arxiv.org/html/2610.37979v1)
- MARASON (ICML 2025; ICEBERG + neural graph matching retrieval augmentation): NIST20 isomer retrieval (truth + up to 49 most Tanimoto-similar isomer decoys), all positive adducts: MARASON 27.8 / 68.5 / 82.7 (top-1/5/10) vs ICEBERG with CE 20.2 / 63.9 / 79.3, MassFormer 19.1 / 55.0 / 71.6, SCARF 18.7, NEIMS-GNN 17.5, random 2.6. [M+H]+ only: MARASON 33.1, ICEBERG-CE 27.0, FraGNNet 23.8, Graff-MS 21.1. Scaffold split: MARASON 28.3 vs ICEBERG 20.6. Weights trained on NIST20 only given to NIST licensees; code "upon peer review" — [MARASON arXiv 2502.17874](https://arxiv.org/html/2502.17874v1)
- ms-pred README (Oct 27 2025): ICEBERG now has MassSpecGym-compatible weights and codebase — [MassSpecGym GitHub](https://github.com/pluskal-lab/MassSpecGym)
- Coley-group audit (scaffold split, tuned MIST, fingerprint ranking): MassSpecGym official-formula top-1/5/10 0.231 / 0.382 / 0.473; NPLIB1 (natural products, PubChem same-formula) scaffold 0.124 / 0.261 / 0.348 vs random split 0.618 / 0.738 / 0.785; DreaMS-NN on NPLIB1 scaffold 0.088 — [Audit_ML_MS_analysis](https://github.com/coleygroup/Audit_ML_MS_analysis/blob/main/DETAILED_RESULTS.md)

### Inferences
- For CASMI26 isomer lists, the leaderboard ordering is: learned fusion (MS-AGG ~47) > MIST-SOUR (43) > MIST-4M-aug (40-41) ~ GLACIER (39.5) > ICEBERG (36) >> FLARE (23) > MVP (14) ~ NN (13) > JESTR (12). The team already runs GLACIER + ICEBERG, i.e. the two strongest single scorers that are not MIST.
- The one large public gap in the current stack appears to be MIST trained with millions of simulated spectra (fingerprint prediction, a different kind of signal than spectrum simulation). Its hit@1 matches GLACIER, and it is the base that SOUR improves.
- Mass-track numbers (MVP 35.99, ICEBERG 46.15 in MS-AGG mass pools) are inflated by formula filtering: random with the true formula already gives 12.98. Ignore them for isomer-only lists.
- Simulated-spectra pretraining is the main lever in 2026 papers (MIST 9.6 -> 40.3; Auton MRR 0.23 -> 0.46). Spectrum foundation-model pretraining (DreaMS, MS-JEPA) adds almost nothing once fine-tuned end-to-end.

### Gaps
- No MassSpecGym v1.5 formula-track numbers found for ESP, FraGNNet, MARASON, DreaMS-retrieval, CSI:FingerID/SIRIUS 6, MIST-CF, CMSSP, FIDDLE (FIDDLE predicts formulas, not structures), MS2Mol, or LSM1-MS2. The live leaderboard (massspecgym.onrender.com) was not fetched.
- A search snippet gave FraGNNet 46.64 / 72.56 / 83.58 "hit rate" attributed to the MassSpecGym paper's simulation table. Not verified, and the task definition is unclear, so don't use it.
- LSM1-MS2 / LSM-MS2 (arXiv 2510.26715): no MassSpecGym retrieval numbers and no public weights found — [LSM-MS2](https://arxiv.org/html/2510.26715v1)
- Licenses not verified for MIST, ms-pred (ICEBERG/GLACIER/MARASON), DreaMS, JESTR, MVP, FLARE. Check each repo's LICENSE file before relying on it.

## Q2. Which methods are best at telling isomers apart (formula / same-formula setting)?

### Takeaway
Forward simulators (GLACIER, ICEBERG, MARASON) and simulation-augmented MIST lead on same-formula lists. Contrastive models lose most of their mass-track advantage once the formula is fixed (MVP 36 -> 14). Among neural non-simulator scorers, only FLARE adds signal that holds up under fusion with ICEBERG.

### Cited Findings
- MVP: 35.99 hit@1 on the mass track vs 13.96 on the formula track — [MVP](https://pmc.ncbi.nlm.nih.gov/articles/PMC12642559/)
- Formula track: ICEBERG MCES@1 6.61 and GLACIER 6.53 are the lowest of all methods; even their wrong picks are structurally closest to the truth — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- On NIST20 isomer lists (49 most-similar isomer decoys), MARASON beats ICEBERG by about 7-8 points top-1 (27.8 vs 20.2), and the gain holds on a scaffold split (28.3 vs 20.6) — [MARASON](https://arxiv.org/html/2502.17874v1)
- MS-AGG ablation (formula pools, hit@1): 16 derived features alone 24.05; + ICEBERG -> 44.60; + FLARE alone -> 32.17; + JESTR alone -> 24.44; ICEBERG + FLARE 47.03; adding JESTR on top changes it by -0.05 (95% CI -0.31 to 0.21) — [MS-AGG](https://arxiv.org/html/2611.40614)
- Spectrum-blind shortcuts exist on PubChem-derived isomer lists. PubChem default order alone gives 49.98 hit@1 on the formula track, and ranking by number of chiral atoms gives 4.88. The paper recommends checking any model by replacing the spectrum with a constant — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- Candidate-trained adapters can learn a spectrum-independent prior over decoys: spectrum-blind MRR 0.21-0.30 with candidate negatives — [Separability paper](https://arxiv.org/html/2610.37979v1)
- SMILES-formatting artifacts: a ChemBERTa SMILES classifier scored 99.66 hit@1 on uncorrected lists and 8.20 after uniform canonicalization; DreaMS+ChemBERTa 82.41 -> 6.70 — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)

### Inferences
- The team's four public neural scorers are probably JESTR, MVP, ESP-like or DreaMS-based models. MS-AGG shows a JESTR-class scorer adds nothing once ICEBERG and FLARE are present. Expect little from the weaker contrastive models; FLARE-class (peak-to-atom MaxSim) is the exception.
- The PubChem-order result implies that candidate "popularity" priors (PubChem CID order, patent/literature count) are strong on public benchmarks. Whether that transfers to Enveda NP lists is unknown and must be checked on the team's clean sim (leak-free judge) before use.
- A retrieval-augmented forward model (MARASON-style) is the most direct isomer-discrimination upgrade over ICEBERG. MassSpecGym-trained weights could not be confirmed (the NIST-trained weights need a NIST license).

### Gaps
- No paper found that reports isomer-only results split by NP class or by timsTOF instrument.
- No found 2025-2026 result for CSI:FingerID / SIRIUS 6 on MassSpecGym formula lists under v1.5.

## Q3. Ensembling and test-time tricks (rank fusion, fragment trees, multi-CE merging, negative mode, list calibration)

### Takeaway
Learned pairwise or listwise fusion with per-list standardized scores beats fixed fusion by a lot: about +11 hit@1 over the best single scorer, versus fixed rules (RRF, Borda, rank product) that do worse than ICEBERG alone. Test-time adaptation with simulator feedback (SOUR) adds about 2-5 points to hit@1 and about 4-5 to hit@5. No 2025-2026 retrieval paper found reports multi-CE merging or negative-mode results.

### Cited Findings
- MS-AGG fixed fusion baselines on MSG formula pools (hit@1): global z-mean 30.37; within-pool z-mean 27.81; rank product 26.20; RRF(k=60) 22.99; Borda 20.97. All are below ICEBERG alone (35.94). Pointwise logistic 40.38; pairwise logistic 46.25; LambdaMART 46.98; YetiRank 47.33 — [MS-AGG](https://arxiv.org/html/2611.40614)
- MS-AGG features: 4 predicted fingerprints from a DreaMS head (Morgan r2/r3, Avalon, AtomPair similarities), 6 query-centred molecular-neighbourhood features (similarity of candidate to the training-library nearest-neighbour molecules, K = 10/30/100), 2 candidate-centred spectral-neighbourhood features, 4 joint features, plus 2-3 scorer outputs. Linear ranker = sklearn logistic regression on pairwise differences, C=1, no intercept, features standardized with validation stats. Missing scores set to one unit below the pool minimum — [MS-AGG](https://arxiv.org/html/2611.40614)
- Oracle per-query feature selection would give 66.1 hit@1 vs 47.3 for MS-AGG (headroom). MS-AGG ranks 426 queries (2.4%) first that no single feature ranks first — [MS-AGG](https://arxiv.org/html/2611.40614)
- On a different library (Spectraverse, PubChem pools) the MLP listwise ranker (41.73) beat the linear one (34.47) by about 7 points; on MSG formula pools they tie. The best learner is data-dependent and should be chosen on validation — [MS-AGG](https://arxiv.org/html/2611.40614)
- Query-centred neighbourhood features rely on library spectra of related molecules. The library NN baseline alone gives 13.13 hit@1 on the formula track — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- MIST with top-5 MIST-CF formulas, element-wise max: 32.36 / 47.73 / 63.08 (mass track). Merging formula hypotheses does not help much — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- Collision energy: adding CE to ICEBERG raises NIST20 isomer top-1 from 18.9 to 20.2 (all adducts) and from 25.1 to 27.0 ([M+H]+) — [MARASON](https://arxiv.org/html/2502.17874v1). Where CE is missing, "MSG in the Wild" imputes it by scanning 0-150% NCE in 5% steps and picking the value with the highest entropy similarity between simulated and observed spectra — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- SOUR test-time guidance (query-specific encoder adaptation + simulator-feedback candidate revision): MIST 40.87 -> 43.04 hit@1, 59.27 -> 64.09 hit@5, MCES 7.18 -> 5.83 — [SOUR](https://arxiv.org/html/2612.12176)
- Leakage warnings for fusion features: GLACIER trained on test molecules inflates MIST to 47.01 (vs 40.31 leak-free); MIST-CF trained on test inflates 32.14 -> 36.49; ICEBERG had 36.6% exact structure overlap with the Spectraverse test set and was dropped there — [MSG in the Wild](https://arxiv.org/html/2606.19624v2), [MS-AGG](https://arxiv.org/html/2611.40614)

### Inferences
- If the team's current fusion is a fixed weighted sum or rank average, switching to a pairwise logistic or LambdaMART ranker on per-list z-scored features is the best-supported change, trained on the clean sim (sanpier holdout + 18k timsTOF). Published size: about +11 hit@1 over the best scorer; the team's gain will be smaller because the stack is already fused.
- Cheap features that MS-AGG found additive and the stack may lack: per-candidate Tanimoto to the predicted fingerprint (several fingerprint types), and similarity of each candidate to the molecules of the query's nearest library spectra.
- For multiple collision energies per molecule: simulate at each actual CE and score each, then merge, or pick CE by maximum simulated-observed similarity (the imputation trick). No published A/B test of merge rules was found, so test sum, mean and max on the sim.
- Per-list z-scoring alone (27.81) is worse than global z-scoring (30.37) in the unweighted case. Calibration should be learned, not assumed.

### Gaps
- No 2025-2026 benchmark found with negative-mode retrieval numbers. MassSpecGym is [M+H]+ / [M+Na]+ only, and MARASON reports positive adducts only. Negative-mode support for ICEBERG/GLACIER/FLARE was not confirmed.
- SIRIUS fragmentation-tree features as fusion inputs were not covered by any fetched 2025-2026 benchmark; no numbers found.
- MS-AGG pages after S4.2 (supplementary) were not read; the code license is not stated.

## Q4. Natural-product-specific scorers and class/taxonomy priors

### Takeaway
The only quantified NP prior found is taxonomic reweighting (Rutz et al. 2019). It gave very large rank-1 gains, but it needs source-organism metadata and occurrence databases (LOTUS-style). No 2025-2026 paper found quantifies CANOPUS/NPClassifier class consistency as a reranking prior. NP data are also harder for modern scorers: MIST scaffold-split top-1 is 12.4% on NPLIB1 vs 23.1% on MassSpecGym.

### Cited Findings
- Taxonomically informed scoring (TIS; 2,107-spectrum benchmark): rank-1 correct annotations ISDB-DNP 214 -> 1,510; SIRIUS 975 -> 1,508; MS-Finder 180 -> 546. F1 gains 1.5x to 7x. The bonus is added to the 0-1-normalized score for the closest shared taxon: family +1, genus +2, species +3; Bayesian-optimized values were 0.81 / 1.62 / 2.55. Example: predicentrine moved rank 9 -> 1, glaucine 7 -> 1 — [Rutz et al. 2019, Front. Plant Sci.](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2019.01329/full)
- In that paper, chemical-class consistency within molecular-network clusters is only a concept (weights unresolved); no consistency-score result is reported — [Rutz et al. 2019](https://www.frontiersin.org/journals/plant-science/articles/10.3389/fpls.2019.01329/full)
- NPClassifier and CANOPUS (spectrum-predicted classes) are used for class-based candidate filtering in NP genome-mining contexts, but no retrieval gain is quantified there — [Louwen et al. 2023, PMC9869629](https://pmc.ncbi.nlm.nih.gov/articles/PMC9869629)
- NPLIB1 (NP benchmark) MIST scaffold-split top-1/5/10 0.124 / 0.261 / 0.348 vs random split 0.618 / 0.738 / 0.785; nearest-neighbour 0.050 scaffold. NP generalization to new scaffolds is the hard case — [Coley audit](https://github.com/coleygroup/Audit_ML_MS_analysis/blob/main/DETAILED_RESULTS.md)

### Inferences
- The truth at ranks 2-25 is the regime where TIS-style priors gave the largest moves (rank 7-9 -> 1). If the CASMI26 data have no organism metadata, the closest proxy is a class-consistency prior: CANOPUS/NPClassifier class from the spectrum vs class of each candidate. That prior is unquantified in the literature and has to be tested on the clean sim.
- An "NP-likeness / known-in-COCONUT-LOTUS" prior is the NP analogue of the PubChem-order shortcut (49.98 hit@1 spectrum-blind on MSG). It could be strong, but it is exactly the kind of prior that can fail to transfer to the hidden set. Validate it only on held-out molecules.

### Gaps
- No 2024-2026 paper found that fine-tunes ICEBERG/MIST/FLARE on NP-only data and reports the retrieval change.
- No public quantified result found for CANOPUS-class reranking.
- No timsTOF-specific retrieval benchmark found. The Enveda/MassSpecGym data include some timsTOF spectra, but no per-instrument breakdown was found.

## Availability for offline Kaggle use (2xT4, no internet at inference)
- ICEBERG: MassSpecGym-compatible weights and code are public (ms-pred), per the MassSpecGym README update of Oct 27 2025 — [MassSpecGym GitHub](https://github.com/pluskal-lab/MassSpecGym)
- GLACIER: implemented in coleygroup/ms-pred; the weights status was not confirmed in fetched pages — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- MIST 4M-aug checkpoint: recommended by the v1.5 paper ("use the MIST 4M-aug checkpoint"); the hosting location was not confirmed — [MSG in the Wild](https://arxiv.org/html/2606.19624v2)
- SOUR: code at github.com/coleygroup/SOUR; weights not stated — [SOUR](https://arxiv.org/html/2612.12176)
- MARASON: NIST20-trained weights only for NIST licensees — [MARASON](https://arxiv.org/html/2502.17874v1)
- FLARE: HF Space HassounLab/FLARE whose code loads pretrained_models/flare.ckpt; whether the checkpoint is downloadable was not verified — [HF Space](https://huggingface.co/spaces/HassounLab/FLARE/blob/main/app_utils/model_utils.py)
- MS-AGG: code "assembled for release" at github.com/HassounLab/MS-AGG — [MS-AGG](https://arxiv.org/html/2611.40614)
- SpecBridge: HF model repo YinkaiW/SpecBridge — [HF](https://huggingface.co/YinkaiW/SpecBridge/blob/main/README.md)
- Auton msms-retrieval code: github.com/autonlab/msms-retrieval — [arXiv 2610.37979](https://arxiv.org/html/2610.37979v1)
- Compute: none of the fetched pages gave inference cost per spectrum. All of these are GNN/transformer models that should run on a T4, but this is unverified.
