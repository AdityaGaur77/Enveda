# Transductive / network-propagation annotation for untargeted MS/MS (2016-2026)

Scope: methods that annotate a whole data set jointly (formula or structure), with measured gains over per-spectrum baselines. Relevance to CASMI26: our current trick (modified cosine >= 0.6, >= 6 matched peaks, soft rerank toward neighbours' candidates, +0.010 MRR on the board) is essentially NAP "Consensus" scoring. The notes below look for stronger variants.

Verification legend: [V] = read in the primary full text this session; [A] = abstract/secondary only; [U] = from memory or not verified, treat as unconfirmed.

## Q1. ZODIAC (Ludwig et al. 2020): joint formula inference by Gibbs sampling

### Takeaway
ZODIAC is true joint inference: a Gibbs sampler over the top-50 SIRIUS formula candidates of every compound, with edges scored by fragmentation-tree similarity. Its gains are largest on a plant natural-product set (Euphorbia dendroides diterpene esters): formula top-1 rose from 49.75% to 96.95%. Better formulas carried through to a +2.8 percentage-point gain in CSI:FingerID structure top-1. It runs on CPU and offline, inside SIRIUS 4.4+.

### Cited Findings
- [V] Paper: Ludwig, Nothias, Dührkop et al., "Database-independent molecular formula annotation using Gibbs sampling through ZODIAC", Nature Machine Intelligence 2:629-641 (2020). Five datasets: dendroides (Euphorbia latex, plant NP), tomato, NIST1950 plasma, diatoms (marine), mice stool; 43-270 ground-truth compounds each — [Reprint PDF](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- [V] Algorithm: one node per (compound, formula candidate) for the top 50 SIRIUS candidates. A "formula not identified" dummy node per compound takes the leftover probability, has no edges, and is valued at (number of unconsidered candidates) x (lowest top-50 probability). The node prior is softmax of the SIRIUS scores, p_j ∝ exp(s_j - s_max). Edges between candidates of different compounds are scored by shared fragments and root losses between their fragmentation trees, with peaks weighted by a non-noise probability (Pareto CDF, x_min=0.002, x_median=0.015) — [Reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- [V] Edge calibration: the raw similarity score is turned into a p-value under a log-normal null fitted per dataset (median and MAD of 100,000 sampled non-zero scores). Edge weight w(uv) = max(0, -log f(s) + log f(τ_uv)). The global threshold τ is set so that 95% of non-zero scores fall below it, because "we naturally expect most edges to be false edges". Each compound also gets its own threshold so that at least 10 of its candidates have 10 or more edges, which keeps nodes from being isolated — [Reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- [V] Sampler: 10 parallel chains, 1,000 burn-in epochs, 2,000 sampling epochs. The output is the posterior marginal per candidate (the "ZODIAC score"). Run time was 1-19 min per dataset on 40 cores. Building the network dominates; the Gibbs sampler itself is negligible. Finding the exact optimum is NP-hard, which is why they sample — [Reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- [V] Formula top-1 results (compounds whose correct formula is in the SIRIUS top 50):

  | Dataset | Correct (SIRIUS) | Correct (ZODIAC) | Error rate change |
  |---|---|---|---|
  | dendroides (plant NP, 75% of compounds with m/z ≥ 605) | 49.75% (98/197) | 96.95% (191/197) | 16.5-fold decrease |
  | dendroides, sodium adducts | 66.17% | 99.50% | 68-fold decrease |
  | tomato | — | — | error 4.81% → 1.48% |
  | NIST1950 | — | — | error 9.57% → 6.38% |
  | diatoms | — | — | error 12.90% → 6.45% |
  | mice stool | — | — | error 32.56% → 18.60% |

  Gains are larger for high-mass compounds — [Reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- [V] Adding confident library hits as fixed "anchors" did NOT improve the error rate (10-fold cross-validation, structure-disjoint) — [Reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- [V] Effect on structures: CSI:FingerID top-1 with the top ZODIAC formula vs the top SIRIUS formula: NIST1950 76.67% vs 76.67%; tomato 71.59% vs 69.32%; diatoms 72.34% vs 65.96%; mice stool 78.95% vs 73.68%. Pooled: 73.83% vs 71.03% (+2.8 pp) — [Reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- [V] Confidence: a ZODIAC score ≥ 0.9 gave more than 93.94% correct while keeping 52-89% of compounds. Raw posteriors are "imprecise" as probabilities but rank well — [Reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- [A] Preprint abstract: on the hardest dataset the error rate fell from 30.23% to 20.93% — [bioRxiv](https://www.biorxiv.org/content/10.1101/842740.full.pdf)

### Inferences
- For CASMI, the transferable idea is the sampler, not formulas. Treat each molecule's 25 candidates as states and give each a prior from our per-spectrum model (softmax). Use pairwise potentials only between candidates of linked molecules, from Tanimoto or MCES similarity weighted by spectral-edge confidence. Read the Gibbs marginals out as the new scores. This is joint, multi-hop inference, while our current method does one pass of local smoothing.
- Three details that matter: calibrate edges as p-values against a null, so that most edges carry no weight; give every node a per-node threshold so it keeps some edges; and add a "none of the 25 is right" dummy state so that weak molecules cannot pull their neighbours.
- The failed-anchor result suggests that clamping confident molecules may not help on its own. Test it rather than assume it.
- The gain was largest on the plant NP set, with large, related diterpene esters forming dense families. That resembles a set of ~400 related plant-extract molecules.

### Gaps
- No ablation of edge threshold vs gain was found in the text read. The gain for isolated compounds (no edges) was not separated out.

## Q2. NAP (da Silva et al. 2018) and its successor ChemWalker: structure-candidate propagation

### Takeaway
NAP was published in PLoS Computational Biology, not PNAS. It reranks MetFrag candidates with the Tanimoto similarity of neighbours' top-n candidates; this is the same family as our current rerank. On 5,467 NIST17 spectra, the median rank of the correct structure went from 5 to 2. Consensus scoring raised first-position rankings by 19.8%, and Fusion scoring (seeded by library hits) by 29.0%. ChemWalker (2023) adds random-walk multi-hop propagation. Both run offline on CPU (Python/R).

### Cited Findings
- [V] Paper: da Silva, Wang, Nothias et al., "Propagating annotations of molecular networks using in silico fragmentation", PLoS Comput Biol 2018, doi 10.1371/journal.pcbi.1006089 — [PMC5927460](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/)
- [V] Benchmark: 5,467 structurally unique NIST17 [M+H]+ spectra, each with modified-cosine ≥ 0.6 to at least one other spectrum. A harder subset of 1,734 spectra keeps only edges with cosine < 0.7, so that neighbours are not near-identical; it gave "very similar" results. Candidates came from a 367,204-molecule biological structure DB — [PMC5927460](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/)
- [V] Two scores: **Fusion** (MetFusion-style) uses neighbours that have spectral-library matches. **Consensus** uses the top n-first in-silico candidates of all direct neighbours, with no library needed. Structural similarity is CDK "extended" fingerprint Tanimoto. Consensus can run after Fusion, using the Fusion ranks to propagate further — [PMC5927460](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/)
- [V] Results:

  | Method | Mean rank of correct structure | Median rank | Notes |
  |---|---|---|---|
  | MetFrag alone | 14.7 | 5 | per-spectrum baseline |
  | Consensus, n-first = 5 | 10.9 | 2 | |
  | Consensus, n-first = 10 | 10.2 | 2 | |
  | Consensus, n-first = 15 | 9.8 | 2 | |
  | Consensus, n-first = 20 | 9.6 | 2 | |

  However, n-first = 1 gave more unique correct compounds at rank 1 than n-first 5-20 — [PMC5927460](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/)
- [V] With n-first = 10: Fusion gave "29.0% increase in the first position ranking" and an 18.4% increase in better rankings within the top 20 vs MetFrag. Consensus applied after Fusion gave 19.8% and 13.0%. These read as relative increases in counts, not percentage points — [PMC5927460](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/)
- [V] Substructure level: unsupervised clustering of reranked candidates found up to 81% of correct substructures in the first-ranked candidate with libraries, and 63% without libraries. NAP was also validated on CASMI 2016, fecal, Euphorbia dendroides extract and fungal-garden data. On one experimental set it gave 113 correct at rank 1 out of 129 annotated, and 54 better rankings than MetFrag — [PMC5927460](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/)
- [V] GNPS default: n-first = 10 candidates of neighbour nodes used for consensus — [GNPS NAP docs](https://ccms-ucsd.github.io/GNPSDocumentation/nap)
- [V] ChemWalker (Bioinformatics 2023) names NAP's limits: it propagates only to first neighbours and exists only as a webserver. ChemWalker builds a weighted graph from the spectral network plus candidate structural similarity (MetFusion weights) and runs a random walk from seed nodes (library matches), so information reaches nodes not directly linked to a match. It is a standalone Python package at github.com/computational-chemical-biology/ChemWalker — [PMC9991053](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9991053/)

### Inferences
- Our +0.010 MRR is the expected size for Consensus-only (no library seeds), and the NAP numbers suggest two upgrades:
  - Fusion-style seeds, which gave the larger gain (29% vs 19.8%). Use test molecules where our model is very confident, or library-matchable ones, as seeds with higher propagation weight.
  - Multi-hop propagation (Consensus after Fusion, or a ChemWalker-style random walk with restart).
- n-first is a real trade-off: n = 1 maximised unique rank-1 hits, while larger n improved the mean rank. Since MRR is dominated by rank 1, sweep n-first (1, 3, 5) on the offline sim.

### Gaps
- The exact NAP consensus formula (how neighbour similarities are summed or normalised and weighted by cosine) was not extracted.
- ChemWalker's measured top-1 gain over NAP was not visible in the abstract text retrieved [gap].

## Q3. NetID (Chen et al. 2021), MetDNA / MetDNA3: global optimisation and recursive propagation

### Takeaway
NetID solves one integer linear program (ILP) over all peaks, linked by mass differences: adducts, isotopes, fragments and biotransformations. MetDNA3 (2025) does recursive propagation over a two-layer network of a reaction knowledge graph and MS2 similarity. Both target formula-level and metabolic-network annotation of primary metabolism, and neither reports a "top-1 over the per-spectrum baseline" number in the text retrieved. Their transfer to ranking 25 NP candidate structures is indirect.

### Cited Findings
- [A] NetID: Chen et al., "Metabolite discovery through global annotation of untargeted metabolomics data", Nature Methods 18:1377-1385 (2021). Peaks are linked by mass differences for adducts, fragments, isotopes or feasible biochemical transformations. Three steps: candidate annotation, scoring, then a global ILP that maximises the sum of node and edge scores, with one formula per peak and one transformation per edge. Applied to yeast and mouse; it found 5 previously unknown metabolites (thiamine derivatives, N-glucosyl-taurine). Code on GitHub/Zenodo, GPL-3, non-commercial — [Nature Methods](https://www.nature.com/articles/s41592-021-01303-3); [OSTI](https://www.osti.gov/biblio/1855984)
- [A] MetDNA3: Zhang, Zeng, Yin, Zhu, "Knowledge and data-driven two-layer networking for accurate metabolite annotation", Nature Communications 16 (2025), doi 10.1038/s41467-025-63536-6. A GNN-expanded metabolic reaction network is mapped onto data via MS1 match, reaction-relationship mapping and an MS2 similarity constraint, then annotations are propagated recursively. Reported: over 10-fold faster propagation; over 1,600 seed metabolites annotated with standards and over 12,000 putative annotations via propagation in common biological samples. Core code: github.com/ZhuMetLab/MrnAnnoAlgo3 — [RePEc abstract](https://ideas.repec.org/a/nat/natcom/v16y2025i1d10.1038_s41467-025-63536-6.html)
- [U] The original MetDNA (Shen et al., Nat Commun 2019) used seeds from library matches, then recursively annotated reaction-paired neighbours, assuming that MS2 similarity is high for reaction pairs. No verified top-1 numbers were found this session.

### Inferences
- The idea worth porting from NetID is the global, exactly solvable objective: maximise node scores plus edge scores subject to one candidate per molecule. With 400 molecules x 25 candidates, an ILP or max-product loopy belief propagation over the network is easily tractable on CPU. It is a deterministic alternative to ZODIAC's Gibbs sampler, but it returns a MAP assignment rather than marginals, so MRR ranks would need max-marginals.
- The MetDNA-style "edge = known biotransformation" idea also applies: an edge whose precursor m/z delta matches a common NP transformation (glycosylation +162.053, hydroxylation +15.995, methylation +14.016, acetylation +42.011, malonyl, caffeoyl and similar) could require candidate pairs that differ by that transformation. That is a much stronger constraint than Tanimoto.

### Gaps
- No measured top-1 vs baseline numbers were retrieved for NetID or MetDNA3 [gap; full texts not fetched].

## Q4. Class-level network consensus: MolNetEnhancer, ConCISE, SNAP-MS; and confidence (COSMIC)

### Takeaway
These methods vote at the compound-class level over molecular families, not over individual structures. Measured accuracy is high but coarse: ConCISE reports over 95% true-positive rate, and SNAP-MS got 31 of 35 subnetworks right (89%). For CASMI they work best as a class-consistency feature: penalise candidates whose class disagrees with the family's consensus class.

### Cited Findings
- [A] ConCISE (Quinlan et al., Metabolites 2022): consensus over subnetwork nodes from library matches plus in-silico class predictions. A superclass needs at least 50% of nodes to agree; class and subclass need at least 70%. It takes the most granular level that passes, and reports a true-positive rate above 95% across ChemOnt levels — [MDPI](https://www.mdpi.com/2218-1989/12/12/1275); [docs](https://zquinlan.github.io/conCISE)
- [A] SNAP-MS (Nat Commun 2022): assigns compound families to subnetworks from the set of molecular formulas in them, using NP Atlas; no reference spectra needed. 31/35 correct (89%). Built for microbial NPs — [PMC9852437](https://pmc.ncbi.nlm.nih.gov/articles/PMC9852437)
- [A] COSMIC (Hoffmann et al., Nat Biotechnol 2022): a per-annotation confidence score (0-1) on top of CSI:FingerID, combining kernel-density p-values with a directional SVM. It produced 1,715 high-confidence annotations absent from libraries across 17,400 runs, and 315 manually validated structures absent from HMDB. It is a per-spectrum confidence, not transductive — [PMC8926923](https://pmc.ncbi.nlm.nih.gov/articles/PMC8926923/)
- [U] MolNetEnhancer (Ernst et al., Metabolites 2019) combines GNPS networking, MS2LDA substructures, NAP and DEREPLICATOR outputs with ClassyFire, then reports the most frequent class per molecular family. No search result confirmed its details or any measured accuracy.

### Inferences
- COSMIC-style confidence is useful as the seed selector for Fusion-style propagation (Q2) and as a per-node gate, so that low-confidence molecules receive more neighbour influence.

### Gaps
- No top-1 structure gains were found for any class-consensus method. Spec2Vec or MS2DeepScore-network reranking papers with measured top-1 gains were not found in this pass [gap; not searched in depth].

## Q5. Chemotaxonomic / co-occurrence priors (Rutz 2019 TIS; TIMA / LOTUS)

### Takeaway
Taxonomically informed scoring (TIS) gave the largest measured top-1 gains in this whole area. On 2,107 NP spectra, Sirius rank-1 went from 975 to 1,508 (46.3% to 71.6%), ISDB-DNP from 214 to 1,510, and MS-Finder from 180 to 546. But the benchmark knows each compound's true source organism and uses the same structure-organism DB, so the gain is optimistic. TIMA, its R successor with LOTUS, runs offline on CPU.

### Cited Findings
- [V] Rutz et al., "Taxonomically Informed Scoring Enhances Confidence in Natural Products Annotation", Front. Plant Sci. 2019, doi 10.3389/fpls.2019.01329. Benchmark: 2,107 characterised NPs, each with a unique documented biological source, matched against DNP-derived structure-organism pairs — [PMC6824209](https://pmc.ncbi.nlm.nih.gov/articles/PMC6824209/)
- [V] Algorithm: the tool's score is normalised to [0, 1]. A taxonomic bonus is added when the candidate's documented source matches the sample's source: +1 at family, +2 at genus, +3 at species. The maximum bonus per candidate is taken, then candidates are reranked. The bonus is deliberately large enough to override the spectral score — [PMC6824209](https://pmc.ncbi.nlm.nih.gov/articles/PMC6824209/)
- [V] Rank-1 correct, before → after TIS:

  | Tool | Before | After |
  |---|---|---|
  | ISDB-DNP | 214 (10.2%) | 1,510 |
  | Sirius | 975 (46.3%) | 1,508 |
  | MS-Finder | 180 (8.5%) | 546 |
  | Union of the three tools | 1,110 (52.7%) | 1,786 (84.8%) |

  F1 rose 7-fold (ISDB-DNP), 1.5-fold (Sirius) and 3-fold (MS-Finder) — [PMC6824209](https://pmc.ncbi.nlm.nih.gov/articles/PMC6824209/)
- [V] The paper proposes a metascore: spectral score plus taxonomic distance plus "structural consistency within a cluster" (citing NAP) plus physico-chemical consistency, with weights left open — [PMC6824209](https://pmc.ncbi.nlm.nih.gov/articles/PMC6824209/)
- [A] TIMA (tima-r) is the maintained implementation. It uses LOTUS structure-organism pairs (eLife 2022, doi 10.7554/eLife.70780) by default and can ingest SIRIUS and GNPS outputs — [TIMA GitHub](https://github.com/taxonomicallyinformedannotation/tima); [docs](https://taxonomicallyinformedannotation.github.io/tima)
- [A] A follow-up abstract (Dounoue-Kubo et al.) reports more than 50% correct at rank 1 for Sirius, MSFinder and CFM+Tremolo with taxonomic scoring and an SSS-ID metric; details not verified — [Thieme abstract](https://www.thieme-connect.com/products/ejournals/abstract/10.1055/s-0039-3399846)

### Inferences
- CASMI26 does not give the source organism, so plain TIS cannot be applied directly. It can be made transductive: for each test molecule, collect the LOTUS organisms (or genus and family) of its high-scoring candidates. Pool these across all ~400 molecules into a test-set "pseudo-taxon" distribution, which should peak on the shared plant family or families if the extracts are related. Then give a small bonus to candidates whose LOTUS sources fall in that distribution.
  - Leave-one-out pooling (exclude the molecule itself) avoids self-reinforcement.
  - The bonus must be soft. Rutz's +1/+2/+3 was tuned for a known organism and would overwhelm scores on a noisy inferred one.
- This chemotaxonomic co-occurrence prior is independent of spectral edges, so unlike our network rerank it also helps the singletons with no edges. It may well be additive to the +0.010.
- Risk: LOTUS coverage bias. Well-studied taxa dominate, so the prior may pull toward popular compounds. Test on the clean sim (sanpier holdout plus timsTOF held-out molecules) before any board slot.

### Gaps
- No independent, leak-free benchmark of TIS with an unknown or inferred organism was found. The TIMA 2022 Metabolites paper (doi 10.3390/metabo12020173) and the 2026 Analyst paper (d5an00914f) were not read, so any newer measured gains are unverified.

---
Not fetched or verified this pass: the full MetDNA3, NetID and ChemWalker results; MolNetEnhancer; Spec2Vec and MS2DeepScore network rerank papers. CPU/offline usable: ZODIAC (SIRIUS), NAP code (R, GitHub DorresteinLaboratory/NAP_ProteoSAFe), ChemWalker (Python), NetID (R plus a CPLEX/ILP solver [U]), MetDNA3 core algorithm (GitHub), TIMA plus LOTUS (R). ConCISE and SNAP-MS need online GNPS or NP Atlas.
