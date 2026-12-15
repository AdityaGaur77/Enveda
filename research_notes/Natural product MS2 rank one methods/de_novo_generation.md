# Spectrum-constrained structure generation / de novo elucidation from MS/MS (2021-2026), focus on exact top-1 for novel natural products

Read this first. The best leak-checked exact top-1 numbers, all with a known formula:
- NPLIB1 (natural products, CANOPUS/GNPS): about 14% (FRIGID). Unaudited claims run 17-34%.
- MassSpecGym: about 9% (FRIGID). Higher numbers there were found to be leakage or bugs.

An audit (ICML 2026) shows exact matches come mostly from test molecules that sit within one small edit of a molecule the decoder saw in training. That matches the CASMI26 finding that one-step derivatives of pool molecules help.

The biggest single lever is a generate, simulate, find the mismatch, and re-edit loop guided by a forward model (ICEBERG). It took DiffMS on NPLIB1 from 8.34% to 13.33% top-1.

## Q1. MS2Mol (Enveda) method and numbers on EnvedaDark

### Takeaway
MS2Mol is a transformer encoder-decoder (spectrum to SMILES). On EnvedaDark (novel purified NPs) it gives about 21% close match and 62% meaningful similarity, but very few exact matches. CSI:FingerID beats it on exact match. No clean MS2Mol exact-match percentage could be read because the PDF returned 403.

### Cited Findings
- The abstract says MS2Mol predicts 21% of structures within a close-match threshold and 62% within meaningful similarity. On the top 10% most confident predictions these rise to 98% (meaningful) and 63% (close). — [ChemRxiv v4 listing via search](https://chemrxiv.org/doi/full/10.26434/chemrxiv-2023-vsmpx-v4); [ResearchGate](https://www.researchgate.net/publication/371764523_MS2Mol_A_transformer_model_for_illuminating_dark_chemical_space_from_mass_spectra)
- Close match for MS2Mol is about 20%, against 11% for CSI:FingerID and 7% for modified cosine. A third-party review reports 21.4% vs 11.0%. — [MS2Mol preprint PDF (snippet)](https://chemrxiv.org/engage/api-gateway/chemrxiv/assets/orp/resource/item/648dead54f8b1884b77082da/original/ms2mol-a-transformer-model-for-illuminating-dark-chemical-space-from-mass-spectra.pdf); [Critical review, Anal Bioanal Chem 2024](https://link.springer.com/article/10.1007/s00216-024-05471-x)
- Exact match: "On both test sets, CSI:FingerID outperforms MS2Mol at retrieving the exact match". A snippet shows about 13% for CSI:FingerID; MS2Mol's own figure was cut off. Exact match means an identical InChIKey first block (14 characters); a stereo-ignored variant is also reported. Enveda's blog says very few results were exact matches. — [MS2Mol preprint (snippet)](https://chemrxiv.org/engage/api-gateway/chemrxiv/assets/orp/resource/item/648dead54f8b1884b77082da/original/ms2mol-a-transformer-model-for-illuminating-dark-chemical-space-from-mass-spectra.pdf); [Enveda blog](https://www.envedabio.com/posts/ms2mol-a-transformer-encoder-decoder-model-for-exploring-the-dark-chemical-space-of-nature)
- EnvedaDark size: one source says "226 natural products not currently found in major databases", another says "454 known natural products". The sources conflict and this is unverified. — [search summary of ResearchGate/ChemRxiv](https://www.researchgate.net/publication/371764523_MS2Mol_A_transformer_model_for_illuminating_dark_chemical_space_from_mass_spectra)
- A 2026 review says supplying the oracle formula lifts MS2Mol close-match accuracy by "several percentage points" but gives no exact number. — [Molecules 31(5):769, 2026 review](https://www.mdpi.com/1420-3049/31/5/769)
- MS2Mol's authors argue that exact match is biased against database methods, which cannot produce an exact hit for a novel compound. That is why they report close and meaningful thresholds. — [MS2Mol preprint (snippet)](https://chemrxiv.org/engage/api-gateway/chemrxiv/assets/orp/resource/item/648dead54f8b1884b77082da/original/ms2mol-a-transformer-model-for-illuminating-dark-chemical-space-from-mass-spectra.pdf)
- MS2Mol's metric definitions are cited as one of four "close/meaningful match" implementations that differ across codebases. — [MassSpecGym in the Wild audit, arXiv 2606.19624](https://arxiv.org/pdf/2606.19624)

### Inferences
- Enveda's own model gets the exact structure for only a small minority of novel NPs. Its strength is a close analog: about 1 in 5 at close match. For CASMI26 exact top-1 this argues for using a generator to propose a scaffold or neighbourhood, then an exact-match ranking or edit step, not trusting the generator's top-1.
- The close-match tier is the population that one-step edits can convert to exact matches.

### Gaps
- The exact MS2Mol percentage on EnvedaDark is unknown, as is the exact 226 vs 454 count. All ChemRxiv/ResearchGate PDF fetches returned 403, and a direct curl download was blocked by the permission classifier. Get the PDF by hand to fill this in.
- No public MS2Mol weights or EnvedaDark release (consistent with local `research/envedadark/NOTES.md`).

## Q2. Exact-match rates of de novo generators on MassSpecGym and NPLIB1

### Takeaway
On leak-corrected MassSpecGym (formula given), top-1 exact accuracy is 0-3% for almost all published generators and 8-9% for FRIGID. On NPLIB1 (natural-product heavy) the best verified result is FRIGID at 14.16% top-1 / 25.27% top-10. Larger claims (MolForge 28-31%, DualLGD 34%/24%, MS-GPT 17%) are either shown to be inflated or not yet audited.

### Cited Findings
Formula is known in every row unless noted. Accuracy is exact 2D InChIKey match. Tanimoto is a separate column, not exact match.

**NPLIB1, from FRIGID Table 1** ([FRIGID, arXiv 2604.16648 / ICML 2026](https://arxiv.org/abs/2604.16648)). Rows were mapped from pdftotext output; DiffMS, MS-BART and FRIGID match other sources.

| Method | Top-1 acc | Top-1 Tanimoto | Top-10 acc |
|---|---|---|---|
| Spec2Mol | 0.00% | 0.12 | 0.00% |
| MADGEN | 2.10% | 0.22 | 2.39% |
| MIST+Neuraldecipher | 2.32% | 0.35 | 6.11% |
| MIST+MolForge (MIST 2M-aug) | 5.62% | 0.43 | 11.36% |
| MIST+MSNovelist | 5.40% | 0.34 | 11.04% |
| MS-BART | 7.45% | 0.44 | 10.99% |
| DiffMS | 8.34% | 0.35 | 15.44% |
| FRIGID-base | 13.31% | 0.50 | 20.15% |
| FRIGID (10 ICEBERG refinement rounds) | **14.16%** | 0.51 | **25.27%** |

- DiffMS plus ICEBERG refinement on NPLIB1 goes from 8.34% to 13.33% top-1 and from 15.44% to 23.29% top-10. — [FRIGID Table 3](https://arxiv.org/abs/2604.16648)
- Unknown formula on NPLIB1 (top-5 MIST-CF hypotheses, same total budget): FRIGID drops from 14.16% to 12.33% top-1, and FRIGID-base from 13.31% to 11.60%. — [FRIGID Table 7](https://arxiv.org/abs/2604.16648)
- FRIGID refinement settings are stable, with 13.8-15.0% top-1 across hyperparameters. — [FRIGID Table 5](https://arxiv.org/abs/2604.16648)
- NPLIB1 close match: FRIGID 49.08% vs DiffMS 39.19%. — [FRIGID Table 4](https://arxiv.org/abs/2604.16648). The column alignment in pdftotext was messy, so treat these as approximate.

**MassSpecGym de novo with bonus (formula given), corrected leaderboard** ([MassSpecGym in the Wild, arXiv 2606.19624, ICML 2026, Table 5](https://arxiv.org/pdf/2606.19624); same values in [FRIGID Table 1](https://arxiv.org/abs/2604.16648))

| Method | Top-1 acc | Top-1 Tanimoto | Top-10 acc |
|---|---|---|---|
| SMILES / SELFIES Transformer, random, MIST+MSNovelist, Spec2Mol, MIST+Neuraldecipher | 0.00% | 0.03-0.14 | 0.00% |
| MADGEN (predicted scaffold) | 1.31% | 0.20 | 1.54% |
| MS-BART (2D InChIKey) | 1.26% | 0.23 | 1.28% |
| DiffMS | 2.30% | 0.28 | 4.25% |
| FOAM (DiffMS + formula-matched PubChem seeds) | 1.50% | 0.35 | 10.28% |
| MSAnchor | 2.68% | 0.32 | 4.67% |
| MIST+MolForge (corrected, MIST 4M-aug) | 3.29% | 0.31 | 5.65% |
| MIST+MolForge (inflated, buggy batched MIST checkpoint) | 31.75% | 0.68 | 40.55% |
| FRIGID-base (MIST 4M-aug) | 8.21% | 0.38 | 9.82% |
| FRIGID (MIST 4M-aug, 10 rounds) | **9.05%** | 0.39 | **12.23%** |
| FRIGID arXiv v2 (test-informed augmentation, excluded) | 18.29% | 0.43 | 22.00% |

- FRIGID falls from 9.05/12.23% to 4.97/6.80% when scored by full InChIKey (stereo included) instead of 2D. — [audit](https://arxiv.org/pdf/2606.19624)
- The original MolForge paper claims 28.27% top-1 / 36.11% top-10 (v1) and 31% / 40% (v3) on MassSpecGym. With ground-truth fingerprints it reaches 46.00% / 59.28%, and it scores 0% without decoder pretraining. — [arXiv 2508.04180v1](https://arxiv.org/html/2508.04180v1); [v3](https://arxiv.org/html/2508.04180v3). The audit traced the inflation to a padding-mask bug in batched MIST and an unreproducible "MIST vDiffMS" checkpoint. The same pipeline gives 31.75% at batch size 24, 10.73% at batch size 1, and 3.29% with a clean MIST. — [audit Table 4](https://arxiv.org/pdf/2606.19624)
- The audit found evaluation problems in at least 17 of 26 papers reporting MassSpecGym results. — [audit (search summary)](https://arxiv.org/pdf/2606.19624)

**Other 2025-2026 claims (not in the audited table; treat as unverified):**
- Test-time-tuned transformer (Mismetti, Alberts, Krause, Graziani): pretrained on simulated spectra, then tuned at test time on the novel experimental data. Top-1 is 3.16% on MassSpecGym and 12.88% on NPLIB1 (v1). An NPLIB1-Full configuration reaches 17.28% top-1 (v2). — [arXiv 2510.23746](https://arxiv.org/abs/2510.23746); [search summary](https://arxiv.org/html/2510.23746v2). The audit names test-time tuning pipelines pretrained on ICEBERG simulations as a class at risk of synthetic-data leakage. — [audit A.2](https://arxiv.org/pdf/2606.19624)
- MS-GPT conditions a molecule language model on a calibrated band of predicted fingerprints plus the formula, then pools and ranks candidates by generation frequency and similarity. It reports 17.1% / 27.6% top-1/top-10 on NPLIB1 and 10.2% / 13.2% on MassSpecGym. — [arXiv 2607.23607](https://arxiv.org/abs/2607.23607). The audit's Hugging Face dataset "harrylau/ms-gpt-18" suggests overlapping authors, which is a possible conflict of interest (inference).
- MARLIN: SSL encoder to fingerprint, then a block-diffusion LM with a mass-shell constraint and **no formula** at all. It reports 16.9% top-1 on NPLIB1, above formula-given baselines. — [arXiv 2607.04774](https://arxiv.org/abs/2607.04774)
- MBGen (many-body enhanced diffusion): 12.20% top-1 on NPLIB1 vs DiffMS 8.34%. — [arXiv 2602.01643](https://arxiv.org/html/2602.01643v1)
- DualLGD (atom stream plus line-graph bond stream diffusion): 34.37% top-1 on NPLIB1 and 23.89% on MassSpecGym, "about 3x" SOTA, without pretraining. This is not audited, and its MIST checkpoint and split are unknown. — [arXiv 2605.07048](https://arxiv.org/abs/2605.07048)
- FlowMS (flow matching): cites MS-BART 7.45% on NPLIB1; its own numbers were not extracted. — [arXiv 2603.18397](https://arxiv.org/pdf/2603.18397)
- MSNovelist (2022): 25% correct at rank 1 and 45% retrieved on 3,863 GNPS spectra, vs CSI:FingerID database search at 39% top-1. The 2026 review says these GNPS-split numbers are "likely inflated by leakage". MIST+MSNovelist scores 0% on MassSpecGym. — [Nat Methods 2022](https://www.nature.com/articles/s41592-022-01486-3); [Molecules review](https://www.mdpi.com/1420-3049/31/5/769)
- MS2SMILES: 45.1% top-10 on the original GNPS splits, also flagged as probably leaky. — [Molecules review](https://www.mdpi.com/1420-3049/31/5/769)
- MassGenie: no benchmark exact-match number found.

### Inferences
- What makes the working ones work:
  - (a) A strong fingerprint encoder (MIST, trained with formula annotations; Tanimoto 0.731 vs 0.627 without, per [MolForge](https://arxiv.org/html/2508.04180v1)).
  - (b) A decoder pretrained on millions to billions of molecules. With no pretraining, accuracy is 0%.
  - (c) The formula as a hard constraint.
  - (d) Many samples ranked by agreement: frequency, fingerprint Tanimoto, or forward-simulated spectrum.
  - (e) Iterative forward-model-guided local edits, which add about 1 to 5 points of top-1.
- NPLIB1 numbers (natural products) run about 1.5x MassSpecGym's under the same method. NP chemistry seems more learnable from fingerprints, probably because NP scaffolds recur.
- For CASMI26 the absolute ceiling for pure de novo is roughly 10-15% exact top-1 even with the formula. On the ~40% of hidden truths absent from candidate lists, that would add at most about 4-6% of the total score at best, and less with a predicted formula and timsTOF spectra. Our dnv1 result of 0/64 is in line with the sub-3% methods.

### Gaps
- No method's NPLIB1 top-1 is broken down by NP class.
- DualLGD, MS-GPT, MARLIN and MBGen have not been independently reproduced.
- JESTR and MS2Prop are retrieval or property models, not generators, so they have no de novo exact numbers.
- "FraGNNet" is a forward model, with 30.3% top-1 for NIST20 retrieval by spectrum simulation, not generation ([Molecules review](https://www.mdpi.com/1420-3049/31/5/769)). SpecTUS numbers were not found in this pass.

## Q3. Analog / scaffold-based "find then edit" generation and measured gains

### Takeaway
Edit-from-a-known-neighbour methods report much higher hit rates than free generation, but only when the neighbour is close. MADGEN gets 12.4% top-10 with an oracle scaffold vs 1.54% with a predicted one. BAM (biotransformation rules on spectral anchors) gets 24.2% correct. The audit shows that exact hits from deep decoders are themselves mostly "near-memorization": small edits of a molecule at Tanimoto 0.98 from the training set.

### Cited Findings
- Audit, near-memorization: per-compound top-1 accuracy rises with the maximum Tanimoto similarity of the test molecule to the encoder and decoder training sets. In one example the decoder reproduced the target "by slightly modifying the closest pretraining molecule (Tanimoto 0.98)" despite a poor fingerprint prediction (Tanimoto 0.61). — [MassSpecGym in the Wild, Fig. 2](https://arxiv.org/pdf/2606.19624)
- Decoder exclusion study: with MolForge decoders plus a clean MIST, top-1/top-10 on MassSpecGym is 8.26/9.76% (2.5M decoder, all test included) vs 6.04/7.89% (Tanimoto < 0.6 exclusion). For a 50M decoder it is 9.56/11.24% vs 8.87/10.38%. Bigger pretraining corpora are less sensitive to analog exclusion. — [audit Table 7](https://arxiv.org/pdf/2606.19624)
- MADGEN (retrieve a scaffold, then decorate it with graph diffusion): 12.4% top-10 exact on MassSpecGym with an oracle scaffold vs 1.54% with its own predicted scaffold. The review calls scaffold prediction "the key bottleneck". — [Molecules review](https://www.mdpi.com/1420-3049/31/5/769); [MADGEN arXiv 2501.01950](https://arxiv.org/html/2501.01950v3)
- FOAM seeds optimization with DiffMS outputs plus formula-matched PubChem structures. Top-10 rises to 10.28% vs DiffMS's 4.25%, but top-1 is 1.50%. Seeding from database neighbours mainly helps recall, not rank 1. — [audit Table 5](https://arxiv.org/pdf/2606.19624)
- FRIGID refinement is a local-edit loop. ICEBERG simulates the candidate's spectrum, atoms or tokens behind unmatched peaks (20 ppm) are masked, then those positions are re-denoised. Accuracy scales log-linearly with inference compute. — [FRIGID](https://arxiv.org/abs/2604.16648); [FRIGID README](https://raw.githubusercontent.com/coleygroup/FRIGID/main/README.md)
- BAM (Biotransformation-based Annotation Method):
  - Takes a spectrally similar known "anchor" and applies 42,307 RetroRules-derived rules to propose the "suspect" structure, then ranks the proposals.
  - Assigns the correct structure in 24.2% of examined anchor-suspect cases.
  - Overall annotation rate on GNPS rises only from 2.3% to 3%.
  - [bioRxiv 2024.02.04.578795](https://www.biorxiv.org/content/10.1101/2024.02.04.578795.full.pdf); [PMC11841678](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11841678/). Full text was blocked (403), so these numbers come from search snippets.
- ModiFinder localizes the modification site on a known analog using shifted peaks; it scores each atom's likelihood. Its follow-up, ModiStruct, frames generation as diffusion inpainting: known substructure, formula, and both MS/MS spectra. No exact-match numbers were found. — [ModiFinder bioRxiv](https://www.biorxiv.org/content/10.1101/2024.02.17.580849.full.pdf); [eScholarship dissertation](https://escholarship.org/uc/item/57j8j38k)
- iMet infers the unknown from mass differences to spectral neighbours. Its top candidate was correct in 69% and the top formula in 88%, but "correct" means structurally similar (Dice threshold), not exact. — [arXiv 1607.04122](https://arxiv.org/pdf/1607.04122)
- MINE 2.0 rule set covers 93% of MetaCyc reactions; candidates are ranked by in-silico MS2 similarity. No exact top-1 benchmark was found. — [search summary](https://academic.oup.com/bioinformatics/article/38/13/3484/6589885)
- MSAnchor ("anchor-extended" de novo) scores 2.68% top-1 / 4.67% top-10 on MassSpecGym. — [audit Table 5](https://arxiv.org/pdf/2606.19624)

### Inferences
- Evidence from three directions points to the same mechanism: exact hits for "novel" molecules come from proposing small edits to a close known molecule.
  - The audit's memorization analysis.
  - BAM, at 24.2% when an anchor exists.
  - MADGEN's oracle-scaffold jump, from 1.5% to 12.4% top-10.
- Our one-step-derivative win fits this pattern. The rate-limiting step is having the right anchor: spectrally or structurally within about one transformation.
- Cheapest likely gains given the literature:
  - (1) Widen the anchor set: analog search, plus our pool, plus scaffold neighbours.
  - (2) Enumerate one-step NP-plausible transformations constrained by the formula, e.g. glycosylation, methylation, hydroxylation, acylation, and RetroRules/BioTransformer-type rules.
  - (3) Rank with a forward simulator (ICEBERG-style peak explanation) and mask-and-re-edit around unexplained peaks, as FRIGID does. The DiffMS+ICEBERG result (8.34% to 13.33% top-1, NPLIB1) is the best measured evidence that forward-model re-ranking and local edits add rank-1 accuracy.

### Gaps
- No paper measured exact top-1 for an "analog search, then rule-based edit, then forward-model rank" pipeline on NPLIB1 or EnvedaDark. BAM's 24.2% denominator (only pairs whose anchor is one rule away?) was not confirmable.
- No numbers found for PROXIMAL, BioTransformer-based MS2 annotation, or NP-likeness-constrained enumeration at exact top-1.

## Q4. Which generation strategy has the highest exact top-1 for NPs when the formula is known

### Takeaway
With the formula known, the best audited approach on natural products (NPLIB1) is a fingerprint-conditioned pretrained decoder plus forward-model-guided iterative refinement: FRIGID at 14.16% top-1, 25.27% top-10. Unaudited newer claims put fingerprint-band querying (MS-GPT, 17.1%) and formula-free mass-shell generation (MARLIN, 16.9%) slightly higher. Close-anchor editing (BAM, 24.2% when an anchor exists) is the strongest when an anchor is available.

### Cited Findings
- FRIGID: 14.16% top-1 on NPLIB1 with the known formula and 12.33% with the top-5 predicted formulas. On MassSpecGym it reaches 9.05%, "almost tripl[ing]" the corrected previous SOTA (MolForge 3.29%). — [FRIGID](https://arxiv.org/abs/2604.16648)
- Forward-model refinement transfers across generators: DiffMS on NPLIB1 goes from 8.34% to 13.33% top-1 with ICEBERG refinement. — [FRIGID Table 3](https://arxiv.org/abs/2604.16648)
- The 2026 review calls formula-conditioned graph diffusion (DiffMS) "the most resilient approach for true unknowns", and scaffold-conditioned generation strong only with an oracle scaffold. — [Molecules review](https://www.mdpi.com/1420-3049/31/5/769)
- Claimed higher, but not audited:
  - MS-GPT: 17.1% on NPLIB1. — [arXiv 2607.23607](https://arxiv.org/abs/2607.23607)
  - MARLIN: 16.9%, no formula. — [arXiv 2607.04774](https://arxiv.org/abs/2607.04774)
  - Test-time-tuned LM: 17.28% on NPLIB1-Full. — [arXiv 2510.23746](https://arxiv.org/abs/2510.23746)
  - DualLGD: 34.37%. — [arXiv 2605.07048](https://arxiv.org/abs/2605.07048)
- For novel NPs specifically (EnvedaDark), the only published generator is MS2Mol: about 21% close match, exact match below CSI:FingerID's ~13%. — [MS2Mol](https://chemrxiv.org/doi/full/10.26434/chemrxiv-2023-vsmpx-v4)

### Inferences
- Ranking for CASMI26 exact top-1 on out-of-list truths, best evidence first:
  1. One-step edits of close anchors (pool, analogs), ranked by forward-simulated spectrum match. This already worked for us and matches BAM, MADGEN-oracle and the memorization evidence.
  2. FRIGID-style mask-and-re-edit of top candidates using unexplained peaks.
  3. Free de novo generation, at roughly 10-15% top-1 even in benchmark conditions, and likely lower on timsTOF and novel NPs.
- If adding a generator, use one only as a proposal source feeding the existing ranker. Its own top-1 should not override a database or edited candidate.
- FRIGID code is public (coleygroup/FRIGID, built on GenMol + MIST + ICEBERG). Its NPLIB1 checkpoint is the closest off-the-shelf match to CASMI26 NP chemistry.
- Risk: ICEBERG and MIST were trained on NPLIB1/MassSpecGym-style Orbitrap/QTOF data. Transfer to timsTOF is unmeasured.

### Gaps
- No exact-match numbers on timsTOF data or on CASMI-style blind NP sets for any generator.
- No head-to-head of "edit known analog" vs "de novo" on the same NP test set.
- The FRIGID NPLIB1 checkpoint's licence and availability on Kaggle offline were not checked.
- The full text of BAM and MS2Mol was not read (403s).
