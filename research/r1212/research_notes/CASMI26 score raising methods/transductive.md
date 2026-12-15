# Transductive and dataset-level methods for MS/MS structure annotation (CASMI26)

Scope: methods that use all test spectra together (molecular networks, consistency across linked molecules, co-occurrence in one sample, class priors for the whole extract) to re-rank each molecule's candidates. Must run offline in a Kaggle notebook.

Our current method: modified-cosine links (threshold 0.6). Each candidate's score is blended with its Tanimoto similarity to the linked molecules' top candidates (weight 0.35). On the public board this is worth +0.010 MRR. It is in effect NAP "Consensus" mode (see Q1).

## Q1. Network annotation propagation (NAP, ZODIAC, ChemWalker, MolNetEnhancer, SNAP-MS, NetID): algorithms and reported gains

### Takeaway
Library-anchored propagation (NAP "Fusion") gave much larger gains than neighbour-candidate consensus. On NIST17, Fusion raised top-1 by 29.0% and Consensus by 19.8%; on CASMI 2016 positive mode, Fusion got 113/136 top-1 against 70/136 for Consensus. Joint inference over all molecules at once (ZODIAC, Gibbs sampling) gave the biggest gain of any method here, cutting formula errors 16.5-fold on a plant extract, but that is for formulas, not structures. Our blend is the weaker Consensus variant. The upgrades are: anchor on confident molecules, use NAP's sigmoid form, and move to joint (Gibbs or iterated) inference.

### Cited Findings
**NAP (da Silva et al. 2018, PLoS Comput Biol)**
- Fusion score formula: Sc = α·f_c + (1−α)·Σ_{j∈neighbours} sig(m_j · t_cj). Here f_c is the candidate's in-silico (MetFrag) score, m_j is the neighbour's spectral-library cosine, and t_cj is the Tanimoto between candidate c and neighbour j's library match. Defaults: α = 0.3, with sigmoid parameters β = −9 and γ = 0.6, "optimized" from MetFusion. — [da Silva 2018, PMC5927460](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/)
- Consensus mode needs no library hit. It uses the same function but replaces the library match with "the maximum structural similarity of up to n first candidates of each neighbor node". Default n_first = 10; values 1–20 were tested. — [PMC5927460](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/)
- Fingerprint: CDK "extended" fingerprint with Tanimoto. Network: cosine ≥ 0.6. Candidates come from MetFrag over 367,204 structures (GNPS, HMDB, SuperNatural II, ChEBI, DNP). — [PMC5927460](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/)
- NIST17 [M+H]+ (5,467 spectra), mean / median rank of the correct structure:

  | Method | Mean rank | Median rank |
  |---|---|---|
  | MetFrag | 14.7 | 5 |
  | Consensus, n_first 5 | 10.9 | 2 |
  | Consensus, n_first 10 | 10.2 | 2 |
  | Consensus, n_first 20 | 9.6 | 2 |
  | Fusion | 4.7 | 1 |
  | Consensus after Fusion | 6.3 | 2 |

  Fusion: +29.0% first-position rankings. Consensus after Fusion: +19.8%. The paper does not say whether these are relative or absolute. — [PMC5927460](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/)
- Only 32.8% of the improved annotations were shared between Fusion and Consensus, so the two are complementary. Fusion alone improved 24.4% of ranks that Consensus did not; Consensus alone improved 6.9%. — [PMC5927460](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/)
- Class-level accuracy of the rank-1 candidate (ClassyFire class): MetFrag 44%, Consensus 66%, Consensus after Fusion 78%, Fusion 84%. The Discussion section gives different figures (38% / 34%) and the paper does not reconcile them. — [PMC5927460](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/)
- CASMI 2016 top-1:

  | Mode | Fusion | Consensus |
  |---|---|---|
  | Positive (136 spectra) | 113 | 70 |
  | Negative (50 spectra) | 44 | 31 |

  — [PMC5927460](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/)
- Euphorbia dendroides plant case: Fusion annotated 11 of 14 nodes as phorboid derivatives and Consensus alone annotated 8 of 14. None of MetFrag's top candidates were phorboids. — [PMC5927460](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/)

**ChemWalker (Borelli et al. 2023, Bioinformatics)**
- A random walk over the network spreads library-seed information beyond direct neighbours. Transition probability p_ij = w_ij / Σ_k w_ik, with edge weight w_ij = α·(f_i + f_j)/2 + (1−α)·sig(m_ij·t_ij), following MetFusion. Here f is the candidate score, m is the spectral cosine between nodes, and t is the Tanimoto between their candidates. Walks start from library-match seed nodes. — [ChemWalker, PMC9991053](https://pmc.ncbi.nlm.nih.gov/articles/PMC9991053/)
- Accuracy: on a 555-spectrum NIST network (top-10 candidates), it "cannot be statistically differentiated from NAP", using at most 10% seed nodes. The gain is reach and speed, not accuracy. 27 RDKit fingerprints were compared; the best one is only named in the supplement. Code is a pip package on GitHub, and there is a GNPS2 workflow. — [PMC9991053](https://pmc.ncbi.nlm.nih.gov/articles/PMC9991053/); [GNPS2 docs](https://wang-bioinformatics-lab.github.io/GNPS2_Documentation/chemwalker_doc)

**ZODIAC (Ludwig et al. 2020, Nat Mach Intell): joint Bayesian inference over all compounds, formula level**
- Model: P(a | D) ∝ Π_c P(D(c) | a(c)) · Π_{u,v} P(u, v | a). Likelihoods are SIRIUS fragmentation-tree and isotope posteriors over the top 50 formulas, plus a "not identified" dummy candidate. The pairwise prior comes from fragmentation-tree similarity between candidate formulas of different compounds. That similarity counts shared fragments and root losses, normalised as s/n1 + s/n2, and is converted to an edge weight w(uv) = max(0, −log f(s) + log f(τ)), where f is an estimated p-value and τ a threshold. Each node keeps a minimum number of edges through per-compound thresholds. — [Ludwig 2020 reprint](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- Exact MAP is NP-hard, so ZODIAC uses Gibbs sampling: 10 parallel chains, 1,000 epochs burn-in, 2,000 epochs of sampling. Each epoch resamples every compound's active candidate given all the others. The ZODIAC score is the marginal posterior. — [Ludwig 2020](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- Results:

  | Dataset | SIRIUS | ZODIAC |
  |---|---|---|
  | Euphorbia dendroides plant extract (197 compounds; 75% have m/z ≥ 605) | 49.75% correct | 96.95% correct (16.5-fold fewer errors) |
  | NIST1950 (error rate) | 9.57% | 6.38% |
  | Tomato (error rate) | 4.81% | 1.48% |
  | Diatoms (error rate) | 12.90% | 6.45% |
  | Mice stool (error rate) | 32.56% | 18.60% |

  — [Ludwig 2020](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf); [Nature MI](https://www.nature.com/articles/s42256-020-00234-6)
- Anchors (library hits) multiply a candidate's likelihood by exp(λ·max(s_l, min_l)/(1−max(s_l, min_l))). In 10-fold structure-disjoint cross-validation, "ZODIAC with anchors does not improve the error rate." — [Ludwig 2020](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)
- The ZODIAC score also works as a confidence filter. The paper reports accuracy above score thresholds and requires connection to at least 5 compounds for its high-confidence list. — [Ludwig 2020](https://bio.informatik.uni-jena.de/wp-content/uploads/2025/07/LudwigEtAl_DatabaseIndependentMolecularFormula_reprint_2020.pdf)

**MolNetEnhancer (Ernst et al. 2019, Metabolites)**
- Sends library hits and in-silico candidates per molecular family through ClassyFire. Reports the most frequent class per family with a "Chemical Classification score", the share of nodes in the family attributed to that class. It is a descriptive layer with no reported re-ranking accuracy gain. Available in Python and R. — [PMC6680503](https://pmc.ncbi.nlm.nih.gov/articles/PMC6680503)

**SNAP-MS (Morehouse et al. 2023, Nat Commun)**
- Annotates whole subnetworks with an NP Atlas compound family using the distribution of formulas in the subnetwork. Example: C10H10O4, C11H12O4 and C11H12O5 match 33, 39 and 39 molecules each, but co-occur in only 5 compound families. Needs no reference spectra. It was extended to plants via COCONUT and compared to NAP. A reviewer warned that common "boring biotransformation" mass deltas occur in every class. — [PMC9852437](https://pmc.ncbi.nlm.nih.gov/articles/PMC9852437)

**NetID (Chen et al. 2021, Nat Methods)**
- Global integer linear programming over all peaks: one formula per peak, with edges for known transformations and adducts. The global optimisation "increas[es] annotation accuracy as estimated by a target–decoy strategy". It works on MS1 formulas, not MS2 structures. — [Nat Methods 2021](https://www.nature.com/articles/s41592-021-01303-3); [PubMed 34711973](https://www.pubmed.gov/34711973/)

### Inferences
- Our blend (Tanimoto to linked molecules' top candidates) is NAP Consensus. In NAP, Fusion, which uses near-certain anchors, beat Consensus by a wide margin: mean rank 4.7 vs 10.2, top-1 113 vs 70 on CASMI 2016. Our closest equivalent is self-anchoring: pick test molecules with high-confidence top-1 (large score margin or high calibrated probability) and treat their top-1 as a pseudo library hit. Then use the Fusion form α·f + (1−α)·Σ sig(m_j·t_cj) only over anchor neighbours, and run Consensus for the rest ("Consensus after Fusion" order). This is close to the PS-T idea already being tested, and NAP's result suggests it is where most of the gain is.
- The sigmoid matters. sig(m·t) with γ = 0.6 means a link adds nothing unless spectral similarity × Tanimoto is clearly high. That is a soft version of our 0.6 link threshold plus a Tanimoto gate. A linear blend at weight 0.35 lets weak links and modest Tanimoto values leak in.
- n_first: NAP's mean rank kept improving from n_first 5 to 20 (10.9 → 9.6). If our consensus uses only each neighbour's top-1, using the score-weighted max over the neighbour's top 5–20 should be more robust.
- ZODIAC's gain on a plant extract (16.5-fold) came from treating the whole run as one joint assignment, not from anchors. The structure-level analogue is iterative conditional modes or Gibbs sampling over candidate structures. Each molecule's candidate is resampled with probability ∝ exp(log p_model(c) + λ·Σ_{j linked} w_ij·T(c, a_j)), where a_j is the neighbour's current assignment. Output the marginals, then blend. This also avoids our one-shot consensus being driven by neighbours' wrong top-1s.
- Anchors did not help ZODIAC, but did help NAP. Formula priors are already strong, while structure ranking is weak. A hard NETSWAP rule therefore only makes sense when the anchor is very confident.

### Gaps
- No found paper applies full belief propagation, a CRF or Gibbs sampling to structure candidates (as opposed to formulas) with reported top-1 gains. COSMIC (Hoffmann et al. 2022) is a confidence score for individual molecules, not network propagation, and I did not fetch it. Searches for 2024–2026 graph neural network re-rankers of molecular-network candidates found no MS-specific papers.
- ChemWalker's best fingerprint and its exact numbers are only in its supplement, which I could not access.
- MetDNA (Shen 2019), which recursively annotates along a metabolic reaction network, was found only as a citation. No numbers.

## Q2. Which spectral similarity to use for links, thresholds, and link precision for natural products

### Takeaway
Learned embeddings (DreaMS, then MS2DeepScore) rank structural relatedness better than modified cosine or spectral entropy. NAP and GNPS use modified cosine ≥ 0.6–0.7, and MS2DeepScore 2.0 used 0.85 as its network cutoff. No source gives one NP-specific precision-versus-threshold curve; tune it on held-out pairs.

### Cited Findings
- DreaMS (Nat Biotechnol 2025): embedding cosine beats MS2DeepScore, modified cosine and spectral entropy on analog search, measured as correlation with Morgan Tanimoto and MCES. Per-panel AUCs vary; I could not access the full text. — [DreaMS, Nat Biotechnol](https://www.nature.com/articles/s41587-025-02663-3)
- MS2DeepScore (2021 preprint): best precision/recall over the whole score range, followed by Spec2Vec, then modified cosine. — [MS2DeepScore preprint](https://www.biorxiv.org/content/10.1101/2021.04.18.440324v1.full.pdf)
- Molecular networks built with MS2DeepScore beat unfiltered modified-cosine networks, but lose to CAST + transitive alignment (network topology cleaning). The threshold was swept rather than fixed. — [Network topology evaluation and transitive alignments, OSTI](https://www.osti.gov/pages/servlets/purl/2581756)
- MS2DeepScore 2.0 (Nat Commun) uses an edge cutoff of MS2DeepScore > 0.85. In its example, a pair has predicted structural similarity 0.7 while modified cosine gives only 0.3. — [MS2DeepScore 2.0 preprint](https://www.biorxiv.org/content/10.1101/2024.03.25.586580v1.full)
- NAP benchmark network: cosine ≥ 0.6, with a robustness check on edges below 0.7 that gave "very similar results". — [PMC5927460](https://pmc.ncbi.nlm.nih.gov/articles/PMC5927460/)
- A comparison of cosine, modified cosine and neutral-loss alignment for finding structurally related molecules exists (bioRxiv 2022.06.01.494370), but the page was blocked (403). — [bioRxiv](https://www.biorxiv.org/content/10.1101/2022.06.01.494370.full.pdf)

### Inferences
- Cheap test: define the edge weight as a learned or combined score, for example the max of modified cosine and DreaMS or MS2DeepScore embedding cosine if either model is already in the notebook. Keep the sigmoid-style gate. Use a top-K neighbour cap (for example K = 10, as in GNPS) instead of a single global threshold; it stops big homologous clusters from dominating.
- Calibrate link precision offline without test relatedness: on training or held-out spectra, measure P(Tanimoto ≥ 0.7 | similarity bin) for each similarity measure. Then set the blend weight per link to that precision (w_ij = P(related | s_ij)) rather than a fixed 0.35 above a 0.6 threshold.

### Gaps
- No exact precision-by-threshold numbers for natural products were retrieved: the OSTI and bioRxiv full texts failed to load, and the Nature full text is paywalled.

## Q3. Taxonomic and biosynthetic consistency within one extract (Rutz 2019, TIMA), and the "consistency with network neighbours" component

### Takeaway
Taxonomic reweighting raised top-1 sharply when the source organism was known: ISDB-DNP went from 214 to 1,510 of 2,107. We do not know the organism. However, TIMA's second component, chemical-class consistency with network neighbours, needs no taxonomy and is fully transductive. It can be copied directly.

### Cited Findings
- Rutz 2019 (Front Plant Sci): native scores are rescaled to 0–1, and a taxonomic bonus is added for a candidate whose source organisms match the sample at family / genus / species (default 1 / 2 / 3; Bayesian-optimised 0.81 / 1.62 / 2.55). — [PMC6824209](https://pmc.ncbi.nlm.nih.gov/articles/PMC6824209/)
- Benchmark of 2,107 entries, top-1 correct:

  | Tool | Before | After | F1 change |
  |---|---|---|---|
  | ISDB-DNP | 214 | 1,510 | ~7-fold |
  | SIRIUS 4.0 | 975 | 1,508 | ~1.5-fold |
  | MS-Finder | 180 | 546 | ~3-fold |

  Pooled unique top-1 rose from 52.7% to 84.8%. The 2019 paper itself has no cluster-consistency step; it is only proposed. — [PMC6824209](https://pmc.ncbi.nlm.nih.gov/articles/PMC6824209/); [PubMed 31708947](https://pubmed.ncbi.nlm.nih.gov/31708947)
- TIMA (current R package) adds chemical consistency. `clean_bio.R` only evaluates features with ≥ 2 network neighbours; the default cap is 16 neighbours. Neighbour candidates are weighted by their bio-weighted score and by edge similarity. For each class level (ClassyFire kingdom, superclass, class, direct parent; NPClassifier pathway, superclass, class) it computes the dominant neighbour class and a consistency score. — [tima clean_bio.R](https://github.com/taxonomicallyinformedannotation/tima)
- `weight_chemo.R`: a candidate earns the level weight if its own class equals the dominant neighbour class at that level. score_chemical is the max over levels. Defaults: NPClassifier pathway 0.333, superclass 0.666, class 1.0; ClassyFire kingdom 0.25, superclass 0.5, class 0.75, parent 1.0. The weight can optionally be multiplied by the consistency score (`weight_by_pred_score`). — [tima weight_chemo.R](https://github.com/taxonomicallyinformedannotation/tima)
- Final score = 0.4·spectral + 0.4·biological + 0.2·chemical; the weights must sum to 1. The biological ladder runs from domain 0.10 to species 0.90 / variety 1.00. — [tima prepare_params_advanced.yaml](https://github.com/taxonomicallyinformedannotation/tima)

### Inferences
- Without taxonomy, drop the biological term and use roughly final = 0.8·spectral + 0.2·chemical, or tune the weight. Consistency at the class level is more robust than our Tanimoto-to-neighbour-top-1. It rewards same-pathway candidates even when exact scaffolds differ, which NAP also showed: Consensus moved rank-1 class accuracy from 44% to 66–78%.
- Our failed LOTUS organism-table priors are a different thing (guessing the organism). TIMA consistency needs only an NPClassifier label per candidate. Precompute these offline for the candidate library and ship them as a lookup table, since inference has no internet.

### Gaps
- TIMA's own benchmark gain from the chemical-consistency term alone was not found.

## Q4. Class priors for the whole extract (infer the dominant classes from confident molecules)

### Takeaway
No source evaluates a sample-wide class prior with no network edges. The closest evidence is SNAP-MS (subnetwork-level family from formula distributions), MolNetEnhancer (dominant class per family) and the Rutz taxonomic bonus. It is plausible but unproven, and our failed LOTUS prior is a warning.

### Cited Findings
- ZODIAC rests on the premise that compounds in one LC-MS run form a network of related derivatives, and it gained most on a plant extract. — [Jena ZODIAC page](https://bio.informatik.uni-jena.de/software/zodiac/)
- MolNetEnhancer's per-family dominant-class scoring and SNAP-MS's formula-set family assignment are the only published dataset-level class inference found. Neither reports a candidate re-ranking gain. — [PMC6680503](https://pmc.ncbi.nlm.nih.gov/articles/PMC6680503); [PMC9852437](https://pmc.ncbi.nlm.nih.gov/articles/PMC9852437)

### Inferences
- Implementation sketch:
  1. Take test molecules with calibrated top-1 confidence ≥ q.
  2. Build a histogram of NPClassifier pathway and superclass over their top-1 (or confidence-weighted top-5) candidates, with Laplace smoothing.
  3. Compute a log-ratio prior per class against the reference library frequency.
  4. Add λ·log-ratio to each candidate's score.

  Because the hidden test pools several extracts, this is weaker than a per-extract prior; it is really a "test-set class shift" correction. Tune λ on a simulated mix, and expect a small effect.

### Gaps
- No direct published evidence or numbers were found for a global extract class prior used for structure re-ranking.

## Implementation recipe (Kaggle, offline)

Inputs: candidate lists with model scores, fingerprints (Morgan or the existing fingerprints), the pairwise spectral similarity matrix between test spectra, and an NPClassifier lookup table for candidates.

```python
import numpy as np
sig = lambda x, b=-9.0, g=0.6: 1/(1+np.exp(b*(x-g)))  # NAP/MetFusion form; b=-9 makes it a rising step near g
# S[i,j] spectral sim between test i,j (mod-cos or embedding); keep top-K per row, S>=thr
# cand[i] = list of (fp, score01, npc_class); conf[i] = calibrated top-1 confidence
def fusion_consensus(cand, S, conf, alpha=0.3, anchor_q=0.8, n_first=10, K=10):
    out = {}
    for i in cand:
        nbrs = np.argsort(-S[i])[:K]; nbrs = [j for j in nbrs if j != i and S[i, j] > 0]
        new = []
        for fp, s, cls in cand[i]:
            bonus = 0.0
            for j in nbrs:
                if conf[j] >= anchor_q:   # Fusion: anchor = confident top-1
                    t = tanimoto(fp, cand[j][0][0])
                else:                     # Consensus: max over neighbour's first n candidates
                    t = max(tanimoto(fp, c[0]) for c in cand[j][:n_first])
                bonus += sig(S[i, j] * t)
            new.append(alpha*s + (1-alpha)*bonus/max(len(nbrs), 1))
        out[i] = new
    return out
```

The paper's alpha = 0.3 is for MetFrag; for us it needs tuning, and should probably be closer to 0.8–0.9 on our scale. The Gibbs or iterated-conditional-modes variant (in the style of ZODIAC) replaces the neighbour's top-1 with the neighbour's currently sampled candidate. Run about 1,000 burn-in and 2,000 sampling epochs (cheap for a few hundred molecules × 50 candidates), take marginal frequencies, and blend log-marginals into the score. Add the TIMA chemical term: score += w_c·max_level(level_weight·[cand_class_level == dominant_neighbour_class_level]), with w_c ≈ 0.2 and only for molecules with ≥ 2 neighbours.
