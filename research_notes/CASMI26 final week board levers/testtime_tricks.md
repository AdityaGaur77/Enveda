# Cheap test-time tricks for fusing several scorers over one candidate list (MS/MS identification + IR)

Context: pipeline already does a weighted sum of per-list z-scores over ~6 scorers, then rank-1 swap rules when all neural scorers agree. Metric MRR@25 on ~400 lists; one rank-1 flip = +0.0025-0.004.
Already done and closed here: weighted z-sum, mean vs median, NP-likeness, class priors, subformula coverage, neutral-loss rules, PubChem popularity prior (w=0.25), top-list Morgan-Tanimoto medoid consensus (0 fixes).

## Rank aggregation: RRF / Borda / CombMNZ / Kemeny vs score (z-sum) fusion

### Takeaway
RRF beat Condorcet and CombMNZ by about 4-5% MAP in the original 2009 study. But a later controlled comparison (SIGIR 2023) found a tuned convex combination of normalized scores, which is what a weighted z-sum is, beat RRF on every one of 9 datasets by about 0.02-0.03 NDCG. Switching z-sum to RRF is therefore not expected to add top-1 hits. In metabolomics, equal-weight fusion of 6 MS/MS tools added +12 top-1 out of 208 over the best single tool in CASMI 2016. A voting consensus in another study gained on its training set and then lost on its held-out set.

### Cited Findings
- Cormack, Clarke & Buttcher (SIGIR 2009 poster): RRF, score = sum of 1/(k + rank) with k = 60, outperformed Condorcet, CombMNZ and the best single system by about 4-5% MAP on average. It beat Condorcet in all 7 runs (sign test p ~ 0.008) and CombMNZ in 6 of 7 (p ~ 0.04). It is not a clean sweep: on TREC 3, CombMNZ (.4381) beat RRF (.4350). — [Cormack et al. 2009 PDF](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf); [ACM DOI](https://www.doi.org/10.1145/1571941.1572114)
- In a DBLP expert-ranking study, CombMNZ was best on MAP and Condorcet on most other metrics, so the ranking of fusion methods depends on the dataset and the metric. — [Moreira et al. 2015, arXiv 1501.05132](https://arxiv.org/pdf/1501.05132)
- Bruch, Gai & Ingber (SIGIR 2023 / ACM TOIS) compared a convex combination of normalized scores (TM2C2, alpha = 0.8) with RRF (k = 60) on test NDCG. MS MARCO 0.454 vs 0.425, NQ 0.542 vs 0.514, Quora 0.901 vs 0.877, HotpotQA 0.699 vs 0.675, FEVER 0.744 vs 0.721, SciFact 0.753 vs 0.730, DBPedia 0.512 vs 0.489, FiQA 0.496 vs 0.464, NFCorpus 0.327 vs 0.312. The convex combination wins on all 9. — [arXiv 2210.11934 (ar5iv)](https://ar5iv.labs.arxiv.org/html/2210.11934)
- Same paper: RRF tuned on in-domain data reached 0.451 on MS MARCO with k = (10, 4) but transferred badly: 0.621 on HotpotQA and 0.649 on FEVER, against 0.675 and 0.721 at the default. The convex combination needs only a few labeled examples to tune its single weight. — [arXiv 2210.11934](https://ar5iv.labs.arxiv.org/html/2210.11934)
- Same paper on why rank fusion loses: RRF ignores how far apart the scores are, so a candidate's fused score does not move while its rank is unchanged, and the function is non-Lipschitz (it jumps when one score overtakes another). A smoothed RRF beat plain RRF. — [arXiv 2210.11934](https://ar5iv.labs.arxiv.org/html/2210.11934)
- CASMI 2016, Category 2 (MS/MS only, 208 challenges): the "Combined MS/MS" entry weighted 6 entries equally (CFM_orig, CSI:FID, CSI:IOKR_A, MAGMa+, MetFrag, MS-FINDER) and got 82 top-1 and 126 top-3. The best single entry, CSI:FID, got 70 top-1, so fusion added +12 (+5.8 pts). MetFrag+CFM got 41 top-1 against 24 for MetFrag alone and 39 for CFM alone. — [Schymanski et al. 2017, CASMI 2016 automated methods, J Cheminform](https://pmc.ncbi.nlm.nih.gov/articles/PMC5368104)
- Blazenovic et al. 2017 built a consensus by voting: the primary score is the number of tools that rank a candidate, and ties are broken by a sum weighted by each tool's top-10 sensitivity. — [Blazenovic et al. 2017, J Cheminform](https://pmc.ncbi.nlm.nih.gov/articles/PMC5445034)
  - Training set (n = 312), top-1: MetFragCL 52, MAGMa+ 50, CFM-ID 48, MS-FINDER 32. Consensus MetFragCL+CFM-ID 69 (+17 over the best single tool); all 4 tools 62.
  - Validation set (n = 208), top-1: MetFragCL alone 53, consensus MetFragCL+CFM-ID 47, MetFragCL+MS-FINDER+CFM-ID 51, all 4 tools 46. Every consensus lost to the best single tool on held-out data.
  - With database priors, top-1 on validation was 147-151 for single tools and 149 for the consensus, so fusion added roughly nothing once priors were in.
  - The abstract and the results credit different tool pairs with the best numbers (MAGMa+/CFM-ID vs MetFragCL/CFM-ID).
- I found no published metabolomics numbers for Kemeny aggregation or for Borda against z-sum.

### Inferences
- A weighted z-sum is already the form the IR literature finds strongest. Bruch's Lemma 4.2 says z-score and min-max convex combinations are rank-equivalent per query up to a change of weight. Re-normalizing (min-max, sum or rank) without re-tuning the weights should mostly just move where the optimal weights sit.
- If RRF is tried at all, the cheapest safe form is a tie-break, or an extra term with small weight and small k (k around 5-10), not a replacement for the z-sum. Tuned-k RRF is known to overfit (Bruch, Table 3).
- The Blazenovic result is the closest analogue to a "swap when all scorers agree" rule. Vote-count consensus tuned on one set reversed sign on held-out data. Expect the same for agreement rules tuned on ~400 lists unless they are validated on a clean holdout.
- The CASMI 2016 +12/208 gain came from fusing tools of different families with roughly equal skill. Once one strong scorer dominates, the gain from fusion shrinks: with priors added, Blazenovic consensus was 149 vs 147-151 for single tools.

### Gaps
- No metabolomics paper found that reports RRF vs z-sum vs Borda head to head on top-1.
- CASMI 2017 and CASMI 2022 write-ups found give per-team hit rates only. The CASMI 2022 results page lists, for example, Nikolic_KUCA at 38% (21/55 priority attempts) and Duhrkop at 26% (57/222), with no ensemble detail. — [CASMI 2022 results](https://fiehnlab.ucdavis.edu/casmi/casmi-2022-results)
- The exact normalization behind "Combined MS/MS" in CASMI 2016 (equal weights on which normalized scores) was not extracted.

## Per-list score calibration and confidence gating

### Takeaway
The best-documented cheap lever is gating. COSMIC (SIRIUS) predicts whether the top hit is correct from the calibrated score plus the score gap to the runner-up. That supports overriding the fused top-1 only when the margin is small and the alternative signal is strong. Choosing between z-score, min-max and sum normalization matters little (IR theory and experiments). I found no published effect size for per-list softmax temperature or per-scorer isotonic/Platt calibration on top-1 in MS/MS.

### Cited Findings
- Montague & Aslam (CIKM 2001) split metasearch into three steps: normalize, estimate, combine. They compared min-max ("standard"), sum and ZMUV (z-score) normalization, combined with CombSUM or CombMNZ. — [Montague & Aslam 2001 PDF](https://www.khoury.northeastern.edu/home/jaa/papers/MontagueAs01b.pdf); [normalization table, UMass CIIR](https://ciir-publications.cs.umass.edu/pub/web/getpdf.php?id=242)
- Bruch et al.: changing the normalization mainly shifts the best convex weight (Lemma 4.2, Theorem 4.5). They call the choice of normalization "a rather small detail" and prefer theoretical min-max because its best weight is more stable across datasets. — [arXiv 2210.11934](https://ar5iv.labs.arxiv.org/html/2210.11934)
- COSMIC (Hoffmann et al., Nat Biotechnol 2022) first calibrates CSI:FingerID scores with E-value estimates. A linear SVM with enforced feature directions then takes features including the score difference between the top hit and the runner-up, and outputs a probability that the top hit is correct. When only one candidate exists, separate SVMs without the gap features are used. — [COSMIC, PMC8926923](https://pmc.ncbi.nlm.nih.gov/articles/PMC8926923); [Bocker lab post](https://bio.informatik.uni-jena.de/2021/10/cosmic-has-appeared-in-nature-biotechnology/)
- COSMIC thresholds 0.94 / 0.64 / 0.34 / 0.14 gave about 5 / 10 / 20 / 30% exact FDR on independent Agilent QTOF data. On CASMI 2016, 10% FDR was reached at a lower threshold, 0.53, so confidence thresholds shift between datasets. — [COSMIC, PMC8926923](https://pmc.ncbi.nlm.nih.gov/articles/PMC8926923)
- In the CASMI 2016 submissions, ad hoc score transforms (Team Duhrkop added a constant 10,000, Team Verdegem submitted reciprocal MAGMa scores) show that raw scores from different tools are not on a common scale. The organisers' combination had to normalize them. — [Schymanski et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5368104)

### Inferences
- A cheap COSMIC-style gate for the swap rules: let a swap fire only when the fused z-margin between rank 1 and rank 2 is below a threshold t. Pick t on the clean holdout (the sanpier / timsTOF sim), not on the board. On lists with a small margin, a flip is a near coin toss, so flipping costs little when wrong. On lists with a large margin, flips are mostly wrong. This is a margin-gated variant of the existing "all neural scorers agree" rule. Its effect size has to be measured locally; none is published.
- A per-list softmax temperature applied before summing changes the ranking only if the temperature differs between scorers. With one shared temperature it is equivalent to re-weighting. So it is only worth trying as "temperature per scorer", which is just a non-linear reweighting and will overfit easily on 400 lists.
- Per-scorer isotonic or Platt calibration (scorer score to P(correct)), followed by summing log-probabilities, is the principled way to fuse, as in the MetFrag 2019 Bayesian terms (next section). It needs labelled lists (the clean sim) but no retraining of the scorers themselves.

### Gaps
- No paper found that measures top-1 gain from per-list softmax temperature, isotonic or Platt calibration when fusing MS/MS scorers.
- Exact COSMIC feature weights and the gain from the margin feature alone: not extracted; they would be in the Nat Biotechnol Methods section.

## Using candidate-set structure and database priors

### Takeaway
In CASMI contests, metadata priors (reference or citation counts, database presence) dwarf every other lever: reference count alone gave 143 top-1 against 82 for the best in-silico fusion in CASMI 2016. Structural-consensus tricks such as MS2Query multi-hit averaging are published, but for analogue search, not for exact-candidate top-1, which matches the local result of 0 fixes from the medoid consensus.

### Cited Findings
- CASMI 2016 (208 challenges), top-1: reference counts alone 143; MoNA spectral match alone 70; Combined MS/MS (in silico only) 82; Combined MS/MS + RT + references 164. — [Schymanski et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5368104)
- CASMI 2016, metadata effect per tool: MS-FINDER went from 46 top-1 (Cat. 2) to 146 (Team Kind, Cat. 3, the winner with 76% challenge wins). CFM_orig went from 39 to about 120 with database scores (Team Allen added +10 per hit in HMDB, ChEBI, FooDB, DrugBank or a plant database). The table and text disagree slightly: Table 4 shows 117-163 for the CFM+DB entries. — [Schymanski et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5368104)
- Blazenovic 2017: adding DB presence lifted validation top-1 from about 23-53 (in silico) to 147-151. Adding DB + 2 x STOFF-IDENT + 4 x MS/MS library match lifted it to 174-181 (83.7-87.0%). A random-control ranking with DB + MS/MS reached 123/208, so most of the gain comes from the priors. — [Blazenovic et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5445034)
- MetFrag relaunch (2016): ChemSpider/PubChem reference counts and patent counts were added as scoring terms, on the reasoning that many references or patents mean high use. With references + RT, top-1 reached 420 (ChemSpider) and 336 (PubChem) of 473 spectra (89% and 71%). For the ChemSpider-reference-count grid, best 420, 75th percentile 399, median 388, so weight tuning alone moved top-1 by about 30/473. — [MetFrag relaunched, J Cheminform 2016](https://pmc.ncbi.nlm.nih.gov/articles/PMC4732001); [PDF](https://jcheminf.biomedcentral.com/track/pdf/10.1186/s13321-016-0115-9)
- MetFrag 2.4.5 (Ruttkies et al. 2019) added Bayesian scoring terms learned from fragment-peak annotations. On CASMI 2016 (87 spectra), top-1 went from 5 to 21 and top-10 from 39 to 55, beating CSI:IOKR, the 2016 winner. — [Ruttkies et al. 2019, BMC Bioinformatics](https://pmc.ncbi.nlm.nih.gov/articles/PMC6612146); [Zenodo](https://zenodo.org/records/3270947)
- MS2Query re-ranks the top 2000 library hits by MS2DeepScore with a random forest. Two of its five features average scores over about 10 chemically similar library molecules, on the reasoning that close neighbours of a good analogue are also good analogues. It reports reliable analogues for 35% of spectra at an average Tanimoto of 0.63, against 0.45 for modified cosine; a later package version reports 0.67. The 10-molecule figure comes from the PyPI description, not the paper. — [MS2Query, Nat Commun 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10060387); [PyPI](https://pypi.org/project/ms2query/0.4.3)

### Inferences
- The popularity prior is the biggest published lever and is already in the base (w = 0.25). The MetFrag grid (median 388 vs best 420 of 473) shows that the prior's weight is sensitive. The cheapest remaining move here is a careful sweep of that one weight, and perhaps a log vs rank transform of the count, on the clean sim. Because the hidden class mix differs from the public mix, a lower weight is the safer side.
- Database-membership flags in the style of Team Allen and Blazenovic (+1 per curated DB: HMDB, ChEBI, COCONUT/LOTUS, DrugBank) are a different prior from PubChem popularity. Whether this is new locally depends on whether "class priors" already cover it.
- MS2Query-style neighbour averaging helps rank analogues, not exact structures. That is consistent with the medoid consensus giving 0 fixes; I found no evidence that further structure-consensus variants would help top-1.

### Gaps
- No published effect size found for "CANOPUS-guided reranking" or for Tanimoto-weighted voting on exact-candidate top-1.
- The MetFrag relaunch figures for reference score without RT (the 420/336 include RT) were not retrieved; the PMC page was behind a bot check.
- PubChem patent count vs literature count vs a combination: no head-to-head top-1 numbers found beyond the MetFrag 2016 paper's figure.

## Tricks that do not need retention time

### Takeaway
Every lever in the sections above works without RT except the MetFrag 420/336 and CASMI 2016 Combined+RT+Refs figures. Without RT, the published ordering by size is: reference or popularity priors (largest, +60 top-1 of 208 over in-silico fusion in CASMI 2016), then fusing scorers from different families (+12/208), then calibration or gating (no published size).

### Cited Findings
- Reference counts alone (no RT) gave 143/208 top-1 in CASMI 2016, against 82 for MS/MS fusion and 70 for the best single tool. — [Schymanski et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5368104)
- Blazenovic's DB + MS/MS-library priors used no RT and reached 85.6-87.0% top-1 on the validation set. — [Blazenovic et al. 2017](https://pmc.ncbi.nlm.nih.gov/articles/PMC5445034)
- COSMIC confidence uses only MS/MS-derived features (score, runner-up gap, explained intensity, fingerprint cardinality). — [COSMIC, PMC8926923](https://pmc.ncbi.nlm.nih.gov/articles/PMC8926923)

### Inferences
- Ranked for this pipeline at +0.0025-0.004 per flip:
  1. Margin-gated swap rules, COSMIC-style: cheap, untested in the literature, needs a holdout threshold.
  2. A sweep of the popularity-prior weight and transform: largest published sensitivity, but already in base, so only refinement is left.
  3. An RRF term with small k as a tie-break only: literature says it will not beat a convex combination outright.
  4. Per-scorer isotonic calibration followed by summing log-probabilities: principled, but risks overfitting on ~400 lists.
- Any vote-count consensus should be validated on a held-out set before it is spent on the board (the Blazenovic training vs validation reversal).

### Gaps
- No RT-free MS/MS paper found that reports the top-1 gain of rank-1 swap rules or agreement gating by themselves.
