# Re-ranking and fusing candidate structures for MS/MS identification (2025-2026): cheap rank-1 boosts among same-formula candidates

Scope note: about 19 search/fetch calls. Primary sources read: MS-AGG (arXiv 2611.40614), MassSpecGym v1.5 two-stage audit (arXiv 2611.28096), MassSpecGym in the Wild (arXiv 2606.19624), MVP (bioRxiv/PMC 2025), GLMR (arXiv 2511.06259), JESTR (arXiv 2411.14464 / Bioinformatics 2025), Separability-not-Alignability (arXiv 2610.37979, abstract only), Objective mismatch (arXiv 2602.16507, abstract only). ICEBERG Nature Methods 2026 and PMC pages were blocked (paywall / bot check).

## Q1. Which fusion / consensus rules beat simple weighted z-score fusion?

### Takeaway
The one direct 2026 head-to-head (MS-AGG) says fixed rules (Borda, RRF, rank product, global or within-pool z-mean) barely beat, or lose to, the best single scorer on MassSpecGym formula pools. A LambdaMART / YetiRank learned ranker trained on the validation split adds about +11 points top-1 over the best single tool. Almost all of that gain comes from cheap "neighbourhood" features (library kNN), not from smarter score fusion.

### Cited Findings
- MS-AGG (Wang, Chen, Hassoun, Tufts, arXiv v1 30 Nov 2026) aggregates FLARE, JESTR and ICEBERG scores plus 16 derived features with LambdaMART, YetiRank, a listwise-softmax MLP or a linear pairwise ranker. Its fixed-rule baselines are rank product, RRF (k=60), Borda, global z-mean and within-pool z-mean. — [MS-AGG](https://arxiv.org/html/2611.40614)
- MassSpecGym **formula pools** (same-formula candidates), Hit@1: best single tool ICEBERG 35.94%. Global z-mean on scores only 36.30%, within-pool z-mean 36.98%. LambdaMART on annotation scores only 37.93%. LambdaMART with all 19 features 46.98±0.21%, the MS-AGG range being 46.25-47.33%. Pointwise logistic regression 40.38%. — [MS-AGG](https://arxiv.org/html/2611.40614)
- Adding the derived features to z-mean **hurts** it (global 36.30 to 30.37; within-pool 36.98 to 27.81). Unweighted fusion cannot absorb heterogeneous features, and a learned ranker can. — [MS-AGG](https://arxiv.org/html/2611.40614)
- Mass pools: best single ICEBERG 46.15% vs MS-AGG 52.45-54.66%. Best fixed rule (z-mean) 30.68%. — [MS-AGG](https://arxiv.org/html/2611.40614)
- Per-tool ablation on formula pools: derived features alone 24.05%; plus ICEBERG 44.60%; plus FLARE 47.03%; adding JESTR changes Hit@1 by -0.05 points. An extra neural scorer that is correlated with the others adds ~0. — [MS-AGG](https://arxiv.org/html/2611.40614)
- A per-query feature-selection oracle reaches 66.1%, so routing per query has a lot of headroom. — [MS-AGG](https://arxiv.org/html/2611.40614)
- LambdaMART hyperparameters: lr 0.03, ≤31 leaves, depth 5, min 200 samples/leaf, feature_fraction 0.7, bagging 0.8 every 5 iterations, L2 1.0, ≤1000 rounds. Trained on 90% of the benchmark validation queries, model selection on 10%. Features are standardized globally, not per pool. No rank or gap-to-best features were used. — [MS-AGG](https://arxiv.org/html/2611.40614)
- The two-stage MassSpecGym v1.5 audit (Xue, Wu, Zhang, arXiv 17 Nov 2026) uses a **residual LambdaRank** (LightGBM, init_score = anchor score, 50 trees, depth 4, ≤15 leaves, min leaf 50, lr 0.03, L2 10, 3 seeds averaged). Trees learn only a correction on top of the existing fused score. Score-only tree: 21.01 to 26.77/27.86 R@1 (top-5/top-20 rerank). Feasibility tree: 29.29/30.37. Final gated system: 31.05 (+10.05 over Stage 1). — [Audit 2611.28096](https://arxiv.org/html/2611.28096)
- In the same audit, "score channel" features fed to the tree are cheap per-shortlist transforms: standardized logit per checkpoint, its margin to the shortlist max, and the mean, std and range across checkpoints. A **score-only** LambdaRank on these gained about +5.8 to +6.9 R@1 over the mean-logit ensemble. — [Audit 2611.28096](https://arxiv.org/html/2611.28096)
- Its listwise pair-reranker MLP is zero-initialised and added residually: p = s + f(θ). Softmax cross-entropy over the shortlist; the epoch is chosen subject to "damage ≤8%" (the fraction of correct rank-1s that it breaks). — [Audit 2611.28096](https://arxiv.org/html/2611.28096)
- Multiple spectra per compound (MVP): "aggregate-then-rank" (merge into a consensus spectrum, then score) beats "rank-then-aggregate" (average rank and reciprocal rank). The paper gives no numbers for the losing variant. — [MVP, Chen & Hassoun](https://pmc.ncbi.nlm.nih.gov/articles/PMC12642559/)
- Older standard reference: Blaženović et al. 2017 consensus of MetFrag, CFM-ID, MAGMa+ and MS-FINDER on CASMI 2016, plus database boosting ("93% accuracy" in the title, with database info). — [J Cheminf 2017](https://jcheminf.biomedcentral.com/track/pdf/10.1186/s13321-017-0219-x)

### Inferences
- With scorers already fused by weighted z-score, the cheapest likely win is a **residual LambdaRank** (LightGBM, init_score = current fused score, shallow trees, strong regularization). Its features are per-pool score transforms (z, margin-to-max, rank, cross-scorer std/range) plus a few neighbourhood features. Expected gain on same-formula pools is +2 points (scores only) to +11 points (with neighbourhood features), going by MS-AGG and the audit. CPU only, under 1 day.
- Plain Borda, RRF or calibrated averaging are unlikely to beat a tuned z-score fusion. MS-AGG shows the fixed rules within about 1 point of each other and of the best single model.
- The "damage ≤8%" selection rule is directly reusable as a guard metric for any rank-1 flip rule.

### Gaps
- No 2025-2026 paper found that tests per-scorer temperature scaling, isotonic calibration, or Platt-calibrated probability averaging against z-score fusion for MS/MS candidates. CSI:FingerID's Platt-probability fingerprint scoring is the only established calibration practice; I did not verify a 2025 update.
- MS-AGG gives no learning curve, and does not state the absolute number of training queries. It is unknown how many labelled queries are needed. The CASMI26 team's labelled set may be much smaller than the MassSpecGym validation split (~17k spectra).

## Q2. 2025-2026 papers reporting rank-1 gains on formula-restricted (isomer-hard) retrieval, and the trick behind each

### Takeaway
On MassSpecGym formula pools, published single neural scorers sit at 10-14% top-1 (MIST 9.6, JESTR 11.9, MVP 14.0). ICEBERG (simulator) is about 36%, and learned aggregation about 47%. The tricks that moved formula-pool top-1 are: (a) a forward simulator in the mix, (b) library-neighbourhood features inside an LTR, (c) consensus spectra across multiple spectra of the same compound, and (d) candidate-based regularization in training (JESTR, not cheap).

### Cited Findings
- MVP Table 2, Rank@1 mass/formula: MIST 14.64/9.57; ESP 10.71/11.05; JESTR 15.13/11.85; MVP(mol-s) 26.37/11.10; MVP(mol-cs, consensus spectrum) 35.99/13.96. The authors note the formula-annotated peaks mainly help separate **different-formula** candidates. For same-formula candidates the model "may learn composition-level associations", so the gains are much smaller there. — [MVP](https://pmc.ncbi.nlm.nih.gov/articles/PMC12642559/)
- JESTR: regularizing with extra non-training candidate molecules (same-formula decoys) raised rank@1 by 11.4% relative. This is a training-time change and not cheap. Published in Bioinformatics, June 2025 (doi 10.1093/bioinformatics/btaf354). — [JESTR arXiv](https://arxiv.org/abs/2411.14464v3)
- GLMR (arXiv 2511.06259): retrieve top-40 with a contrastive model, then a ChemFormer decoder generates a molecule conditioned on the spectrum and the candidates, and candidates are re-ranked by cosine to the generated molecule. Reported Recall@1 is 68.5% formula and 64.2% mass, vs JESTR 11.8% and MIST 10.9%. **Treat as suspect.** Its "pre-retrieval only" formula R@1 of 46.0% is 4x JESTR. "MassSpecGym in the Wild" shows that non-canonicalized ground-truth SMILES let ChemFormer-type models score 63.89%, which falls to 7.60% once canonicalized. It also requires training a decoder, so it is not cheap. — [GLMR](https://arxiv.org/html/2511.06259v1); [Wild](https://arxiv.org/html/2606.19624v1)
- MS-AGG formula pools: 46.98% (LambdaMART) vs ICEBERG 35.94%. The trick is library-neighbourhood features plus learned aggregation (details under Q1 and Q3). — [MS-AGG](https://arxiv.org/html/2611.40614)
- The audit's mass-feasibility features (combinatorial bond-cut fragments matched within 20 ppm with ±2 H shifts) improved overall R@1. On **same-formula, equal-coverage** validation queries (n=531) the feasibility tree minus the score-only tree was -0.38 points [CI -2.13, +1.38]: no gain on isomers. Bond-cut peak explanation does not separate isomers whose feasible peak sets are identical. — [Audit 2611.28096](https://arxiv.org/html/2611.28096)
- ICEBERG on MassSpecGym: released weights reach a 0.4595 top-1 hit rate. ICEBERG 2.0 is reported at 42% top-1 / 81% top-10 (search snippet; Nature Methods 2026 page paywalled, not verified). — [Nature Methods 2026](https://www.nature.com/articles/s41592-026-03376-4); [news summary](https://letsdatascience.com/news/mit-led-iceberg-20-model-ranks-unknown-molecules-from-mass-s-e2e52790)
- "Separability Is Not Alignability" (Musielinski et al., arXiv 2610.37979) finds that candidate-based objectives reward a **spectrum-independent prior over the benchmark's decoys**, and that simulated spectra beat frozen-geometry alignment. — [arXiv abs](https://arxiv.org/abs/2610.37979)
- "Objective mismatch" (De Waele et al., NeurIPS 2026, using MassSpecGym and Enveda-180) finds that fingerprint-similarity losses can hurt retrieval, with a Pareto frontier between fingerprint accuracy and retrieval. No cheap post-hoc fix is given in the abstract. — [arXiv 2602.16507](https://arxiv.org/abs/2602.16507)

### Inferences
- The forward simulator (ICEBERG-like) is the strongest single signal on same-formula pools, at roughly 3x the inverse models. In a fused ranker it should probably carry more weight on isomer-hard queries than on mass-pool queries. A residual LTR learns that automatically if "candidate pool is all same formula" is given as a feature.
- If CASMI26 provides several spectra per compound (several collision energies or adducts), merging them into one consensus spectrum before scoring is a zero-training change that MVP found better than rank averaging.

### Gaps
- No paper reported a cheap, training-free trick that specifically raises same-formula top-1 for MIST- or DreaMS-style inverse scorers.
- I could not read FraGNNet, ESA, the DreaMS 2025 updates or the COSMIC/CSI:FingerID 2025 updates in this pass; their formula-pool numbers are not covered here.

## Q3. Cheap candidate-level priors (popularity, NP-likeness, occurrence, MS-FINDER) on top of spectral scorers

### Takeaway
Candidate priors carry large, spectrum-independent signal on benchmarks. **PubChem default order (CID order) alone gives 49.98% Hit@1 on MassSpecGym**, and a descriptor-plus-occurrence ranker with no spectrum gives 7.9%. Library-neighbourhood features (how close a candidate is to molecules whose library spectra resemble the query) are the most effective cheap add-on in a learned ranker. I found no 2025-2026 study isolating NP-likeness or COCONUT/LOTUS occurrence as a top-1 booster.

### Cited Findings
- Spectrum-free **PubChem default ranking**: Hit@1 49.98%, Hit@5 54.13%, Hit@20 61.04%, against random 3.06%. Ranking by number of chiral atoms gives 4.88%. — [MassSpecGym in the Wild](https://arxiv.org/html/2606.19624v1)
- Candidate-only ranker (training-split occurrence plus 24 RDKit/physical descriptors, no spectrum): 7.87% query-weighted R@1 and 3.31% connectivity-balanced, vs random 0.40%. Popularity is not isolated from the other descriptors. — [Audit 2611.28096](https://arxiv.org/html/2611.28096)
- A training-mean spectrum (the query spectrum replaced by an average) still gets 13.75% R@1. Swapping in another molecule's spectrum with the same adduct and mass drops R@1 by 9.0 points (15.3 molecule-balanced). A good share of "model" accuracy is candidate prior. — [Audit 2611.28096](https://arxiv.org/html/2611.28096)
- MS-AGG neighbourhood features, all cheap given a reference library with embeddings:
  - nn_max_K{10,30,100}: max Morgan Tanimoto between the candidate and the molecules of the top-K DreaMS-cosine spectral neighbours of the query; nn_mean_K100.
  - pn_msn: max Tanimoto to 100 molecules retrieved by the predicted fingerprint.
  - s_anchor_max / s_anchor_posw: for the 20 training molecules most similar to the candidate, max (or Tanimoto-weighted mean) query-vs-reference spectral cosine.
  - joint_spec_max / joint_mol_*: max of spectral cosine × Tanimoto.
  - These "derived only" features reach 24.05% on formula pools and lift ICEBERG from 35.94% to about 44.6% when combined in LambdaMART. — [MS-AGG](https://arxiv.org/html/2611.40614)
- Older standard references: MetFrag reference scoring (PubMed and patent counts) improved top-1 on environmental standards. PubChemLite/MetFrag reports ranking improvements of 22 to 89% (ChemSpider) and 6 to 71% (PubChem) as the databases grew in annotation content. — [J Cheminf 2021](https://jcheminf.biomedcentral.com/articles/10.1186/s13321-021-00489-0/figures/3); [MetFusion/MetFrag consensus context](https://pmc.ncbi.nlm.nih.gov/articles/PMC5445034)
- The Ertl NP-likeness score is integrated in COCONUT, but 25.2% of COCONUT compounds score negative, so it is not a clean NP indicator. LOTUS has 92.3% species-annotated compounds, against COCONUT's 59.4% with no source. Occurrence priors therefore depend on the database. — [search summary of Gómez-García 2024 and related](https://onlinelibrary.wiley.com/doi/full/10.1002/minf.202400052)

### Inferences
- Cheap prior features to test inside a residual LTR rather than as hard rules: log PubChem CID (lower = older/more common), PubChem reference/patent count, presence in LOTUS/COCONUT, NP-likeness, and number of stereocentres. If CASMI26 candidate lists come from PubChem, the **CID-order prior is the most important to check first**: it was the single strongest spectrum-free signal on MassSpecGym. Its strength on the CASMI26 hidden set is unknown. Measure it on the leak-free sim judge before trusting it.
- The team already closed "network-neighbour swaps" and "analog-to-rank-1" as hard swap rules. MS-AGG's evidence is for the **same signal used as continuous LTR features**: nn_max_K and s_anchor feed the learned ranker rather than overriding rank-1. That is a clearly different variant, and the one the literature reports as working (+9 to +11 points on formula pools).

### Gaps
- No 2025-2026 study isolates NP-likeness, COCONUT/LOTUS occurrence, MS-FINDER structure scores or biosynthetic plausibility as a top-1 booster on top of neural scorers.
- PubChem-order bias may be a MassSpecGym construction artifact and may not transfer to CASMI26.

## Q4. Tricks for stereo / tautomer / regioisomer near-ties (rank-1 vs rank-2)

### Takeaway
The literature has little here. Standard benchmarks score at the 2D connectivity level (first InChIKey block), so stereoisomers count as correct. Peak-explanation features do not separate same-formula isomers, and the only effective isomer-specific methods found are class-specific marker-ion rules (for example bile acids) or retention time.

### Cited Findings
- MS-AGG and the MassSpecGym v1.5 recommendations use the 14-character InChIKey connectivity block, so stereoisomers are matches. Decoys exclude the target's stereoisomers. — [MS-AGG](https://arxiv.org/html/2611.40614); [Wild](https://arxiv.org/html/2606.19624v1)
- Feasibility (bond-cut) features gave -0.38 [-2.13, +1.38] points on same-formula, equal-coverage queries. The paper's Figure 5 shows a same-formula error with identical feasible peak sets. — [Audit 2611.28096](https://arxiv.org/html/2611.28096)
- The audit also reports that errors cluster by molecule, and that removing close training neighbours sharply reduces Stage 1 recall. Near-tie failures are driven by molecular coverage, not by random noise. — [Audit 2611.28096](https://arxiv.org/html/2611.28096)
- Class-specific regio/stereo rules: a MassQL filtering tree of marker ions and **intensity ratios** within narrow m/z windows assigns bile-acid regio- and stereoisomers from MS/MS alone. Library matching fails on that class because the fragments are near-identical. — [bioRxiv 2025](https://www.biorxiv.org/content/10.1101/2025.03.04.641505v1.full.pdf); [PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC12921657/)

### Inferences
- When the CASMI26 metric is 2D (connectivity), canonicalize candidates to the InChIKey first block and merge stereo duplicates before ranking (max or logsumexp of scores). Otherwise stereo copies split votes and compete for rank-1. The team likely already does this; worth a check.
- For regioisomer near-ties, the evidence points to **relative intensity** of diagnostic peaks, not peak presence. Simulators (ICEBERG) model intensity and bond-cut feasibility does not, which favours giving the simulator the deciding vote when the top-2 are same-formula and within a small margin.

### Gaps
- No 2025-2026 general (non-class-specific) method for tautomer or regioisomer tie-breaking with reported top-1 gains was found.
- Retention-time prediction as a regioisomer tie-breaker was not covered (no RT data may be available in CASMI26 anyway).
