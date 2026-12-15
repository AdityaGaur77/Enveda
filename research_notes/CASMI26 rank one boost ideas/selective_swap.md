# Selective rank-1/rank-2 swaps: when to override the top pick

Context: 4 neural scorers + 2 fragmentation simulators + a fused score. Current rule: swap when all 4 neural models prefer rank 2 and the fused margin is positive; raising the swap cap from 15 to 30 per group helped. Goal: find more good swaps of the same kind.

Scoring note used throughout: for top-1 accuracy, a swap scores +1 if rank 2 is the truth, -1 if rank 1 is the truth, 0 if neither. A swap pays only when P(truth = r2 | features) > P(truth = r1 | features) on the selected set. Any rule (vote count, margin, learned model) is just a way to order pairs by an estimate of P(r2) - P(r1); the budget should stop where that difference reaches zero.

## Q1. Literature (2023-2026) on selective prediction, learning-to-defer and ensemble disagreement for top-1 decisions, with simple rules

### Takeaway
No paper studies "swap rank 1 and rank 2 under a budget" directly. The closest results say: (a) top-two margin scores are strong, scale-free confidence signals; (b) monotone recalibration cannot fix a bad ordering, so feature-aware scorers that reorder cases do better; (c) ensemble agreement predicts correctness only when the members' errors are decorrelated; (d) conformal selection can turn a score into an FDR-controlled swap set instead of a fixed budget, though with low power.

### Cited Findings
- Margin scores from raw logits (the "confidence margin" is the top-two logit gap) were more reliable than softmax-based scores across dataset-classifier pairs, including under moderate shift, and are invariant to logit scale. — [Selective Classification Under Distribution Shifts, TMLR 2024](https://arxiv.org/html/2405.05160v1)
- Competing view: p-norm-normalized max logit can give considerable selective-classification gains, so the best score is still debated. — reported in the same search; [arXiv 2405.05160](https://arxiv.org/pdf/2405.05160)
- Rabanser and Papernot (NeurIPS 2025) split the selective-classification gap into Bayes noise, approximation error, ranking error, statistical noise and shift slack. Monotone post-hoc calibration has "limited impact" because it rarely changes the score order. Only richer, feature-aware calibrators meaningfully improve the ordering. — [What Does It Take to Build a Performant Selective Classifier?](https://arxiv.org/abs/2510.20242)
- Selective ensembles abstain when the ensemble's mode prediction cannot be inferred with enough confidence, which is the classic disagreement-abstention rule (ICLR 2022, older than the target window). — [Selective Ensembles for Consistent Predictions](https://arxiv.org/abs/2111.08230v1)
- DEGRE (AAAI 2026) argues that thresholding confidence throws away the ensemble's disagreement information. It meta-learns a gate on both confidence and disagreement and reports a 68.2% average AURC reduction over a standard ensemble baseline. Only the search snippet could be read; the full text was blocked. — [AAAI proceedings](https://ojs.aaai.org/index.php/AAAI/article/view/42473/46434)
- Ensemble Selective Classification (NeurIPS 2026 poster) learns to combine several existing confidence scores post hoc. — [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152721)
- Disagreement between classifiers is easy to compute and correlates strongly and roughly linearly with majority-vote accuracy. — [How many classifiers do we need? (2024)](https://arxiv.org/html/2411.00328v1)
- Counterpoint: model errors are highly correlated within and across model families, so agreement mostly reflects consensus rather than truth, and unanimity can coincide with shared mistakes. — [Consensus is Not Verification (2026)](https://arxiv.org/html/2603.06612)
- A cross-model "jury" preprint reports that consensus accuracy follows a closed-form law from panel statistics (MAE 0.03) when errors are decorrelated, with a shared-error floor as the ceiling. — [LLMs as a Jury (alphaxiv)](https://www.alphaxiv.org/abs/2607.10139.md)
- Conformal selection (Jin and Candès 2023) uses conformal p-values plus Benjamini-Hochberg to pick units whose outcome passes a threshold while controlling FDR. BH on conformal p-values tends to have low power, which motivates newer variants. — [Revamping Conformal Selection, arXiv 2502.16513](https://arxiv.org/html/2502.16513v1); [Gui et al. 2024, conformal alignment](https://arxiv.org/html/2411.17983v1)
- In IR, QPP-driven selective query processing gave only marginal gains and generalized poorly across collections. — [Chifu et al. 2025, arXiv 2504.01101](https://arxiv.org/abs/2504.01101v1)
- AcuRank reranks only uncertain candidates and skips confident ones (uncertainty-gated reranking). — [AcuRank, arXiv 2505.18512](https://arxiv.org/html/2505.18512v1)

### Inferences
- The 4/4-neural-unanimity rule is a disagreement-abstention rule. The literature says it is only as good as the independence of the voters. The 4 neural models probably share training data and architecture biases, so their agreement is likely correlated. The 2 fragmentation simulators are the more independent voters, and their vote is likely worth more per model than a fifth neural vote.
- "Raising the cap from 15 to 30 helped" means the marginal swaps ranked 16-30 still had P(r2) > P(r1). The cap should keep growing until the marginal net turns zero. A fixed cap is a crude stand-in for that threshold.
- Rabanser and Papernot predict that rescaling the fused margin will not find new good swaps. A feature-aware reorder (vote counts, per-model margins, simulator agreement, pool size) is what can.

### Gaps
- No 2023-2026 paper on learning-to-defer or selective prediction applied to a top-1 vs top-2 swap in ranking was found.
- The DEGRE full text could not be read (blocked), so whether its simple vote-count baselines were close to the learned gate is unknown.

## Q2. How MS/MS tools use confidence scores to flag an unreliable top hit, and which features predict that rank 2 is correct

### Takeaway
COSMIC (SIRIUS) is the reference. It is a linear SVM on the calibrated CSI:FingerID score plus candidate-relative features. The score gap to the runner-up and the candidate count were "highly important". Fragmentation-tree and explained-intensity style features got near-zero weight. COSMIC never reranks; it only flags. Learned aggregation of several MS scorers (MS-AGG) beats fixed-rule fusion by a wide margin on Hit@1.

### Cited Findings
- COSMIC confidence uses the E-value-calibrated CSI:FingerID score plus features "such as score differences to other candidates, the total peak intensity explained by the fragmentation tree and the cardinality of the molecular fingerprints". — [Hoffmann et al., Nat Biotechnol 2021, PMC8926923](https://pmc.ncbi.nlm.nih.gov/articles/PMC8926923/)
- Score differences between the hit and the runner-up, and the number of candidates, were "highly important features". A simple fingerprint quality measure and the fragmentation-tree score "received weights close to zero". — [PMC8926923](https://pmc.ncbi.nlm.nih.gov/articles/PMC8926923/)
- Separate SVMs were trained for single-candidate queries (no gap feature possible). Directionality was enforced: a higher CSI:FingerID score must never lower confidence. — [PMC8926923](https://pmc.ncbi.nlm.nih.gov/articles/PMC8926923/)
- COSMIC labels: a top hit is correct only if it is identical to the true structure. Ten-fold structure-disjoint CV on NIST Orbitrap, independent test on Agilent QTOF. — [PMC8926923](https://pmc.ncbi.nlm.nih.gov/articles/PMC8926923/)
- Wrong top hits come either from a wrong candidate outscoring the right one or from the right one being absent. The absent rate was 22.70% in CV and 17.29% on independent data. — [PMC8926923](https://pmc.ncbi.nlm.nih.gov/articles/PMC8926923/)
- Confidence thresholds map to FDR: 0.94 ~5%, 0.64 ~10%, 0.34 ~20%, 0.14 ~30%. — [PMC8926923](https://pmc.ncbi.nlm.nih.gov/articles/PMC8926923/)
- Low COSMIC confidence on a correct hit happens when the database holds several extremely similar structures with near-identical fingerprints and scores. — [Jena group FAQ](https://bio.informatik.uni-jena.de/?p=9468)
- COSMIC "neither changes annotations (re-ranks structure candidates) nor discards any annotations". — [Jena group](https://bio.informatik.uni-jena.de/2021/10/cosmic-has-appeared-in-nature-biotechnology/)
- MS-AGG (Wang, Chen, Hassoun, Nov 2026) learns to aggregate fixed annotation-model scores plus fingerprint and reference-neighbourhood features. On MassSpecGym formula pools, LambdaMART reached 46.98% Hit@1 vs 35.94% for the best single model (+11.0 pts). Pointwise logistic regression reached 40.38%, and fixed-rule aggregation was a weaker baseline. — [arXiv 2611.40614](https://arxiv.org/abs/2611.40614)
- An audit of two-stage MassSpecGym v1.5 retrieval found that a reranker gained 10.05 pts Recall@1 over its Stage-1 ensemble (to 31.05%). Swapping in a different molecule's spectrum (same adduct and precursor mass) cut Recall@1 by only 9.0 pts. A training-mean spectrum still scored 13.75% Recall@1, so a large share of the gain is spectrum-independent candidate prior. Mass-feasibility features helped. Learned peak-fragment similarity did not beat constant coverage. — [Xue, Wu, Zhang, arXiv 2611.28096](https://arxiv.org/abs/2611.28096)
- Adding an ICEBERG spectral score to fixed top-10 lists raised Hit@1 from 29.64 to 31.88% (NPLIB1) and from 30.22 to 31.60% (MassSpecGym). The bootstrap CIs excluded zero (+2.24 [0.62, 3.96]; +1.38 [0.40, 2.80]). — [GEMS, arXiv 2610.23617](https://arxiv.org/pdf/2610.23617)
- Consensus in older CASMI work: on CASMI 2016, combining MetFrag and CFM-ID raised Top-1 from 5 to 13 cases in a leave-out analysis (n ~ 87). Tool weighting and the way tools were combined "defined the ultimate outcomes". — [PMC5368104](https://pmc.ncbi.nlm.nih.gov/articles/PMC5368104/table/Tab7); [Obrenović et al. 2017](https://doi.org/10.1186/s13321-017-0219-x)

### Inferences
- The swap features best supported by MS evidence are: a small fused gap between r1 and r2 (COSMIC's top feature, read in reverse), the candidate pool size, and agreement from scorers with independent error sources (the simulators). Spectral entropy and explained intensity are weakly supported. COSMIC's explained-intensity and tree-score terms got near-zero weight, so expect little from them as swap features.
- The prior-leak check from the audit paper can be applied per swap. Rescore r1 and r2 with a shuffled or training-mean spectrum. If r2 still beats r1, the preference comes from the candidate prior, not the spectrum, and that swap is suspect. Swaps whose r2 preference vanishes without the real spectrum are the "spectrum-driven" kind to look for more of.
- Near-isomer pairs (high Tanimoto between r1 and r2) are where COSMIC says even correct hits look uncertain. Such swaps are close to coin flips and probably have a lower net gain per swap than structurally distinct pairs. Consider ranking them last within the budget.
- MS-AGG's +6.6 pt gap between LambdaMART and logistic regression suggests that a pairwise or listwise objective beats a pointwise one for this decision. A small pairwise logistic model on (r1, r2) features is the label-light version.

### Gaps
- Supplementary Table 1 of COSMIC (the actual feature weights) was not accessible, so the relative weight of gap vs candidate count is not quantified here.
- MS-AGG's abstract does not say whether score gaps or inter-scorer agreement were features, or how many top-1 changes were gains vs losses.
- No MS paper was found that reports gain vs loss counts for top-1 changes, or that conditions reranking on the first-stage margin.

## Q3. Base rate: how often is the truth at rank 2 when rank 1 is wrong?

### Takeaway
No source reports Hit@2 directly. Published Hit@1 and Hit@5 imply that ranks 2-5 together hold about 20-36 percentage points of all queries, roughly 5-9 pts per rank on average. Rank 2 is probably above that average. Combined with COSMIC's ~17-23% "truth absent" rate, P(truth at r2 | r1 wrong) is likely around 10-20%, far below 50%. A swap must therefore be heavily filtered to pay.

### Cited Findings
- MassSpecGym (mass pool, at most 256 candidates): MIST Hit@1 14.64, Hit@5 34.87, Hit@20 59.15. Formula pool: MIST 9.57 / 22.11 / 41.12. — [MassSpecGym, arXiv 2410.23326](https://arxiv.org/html/2410.23326)
- JESTR (Bioinformatics 2025) Hit@1 / @5 / @20: NIST20 38.62 / 59.64 / 81.03; NPLIB1 45.76 / 81.53 / 95.77; MassSpecGym mass pool 15.13 / 36.75 / 60.32. The paper reports no rank@2 or rank@3. — [JESTR, PMC12233093](https://pmc.ncbi.nlm.nih.gov/articles/PMC12233093/)
- In the same paper, SIRIUS reached 19.04% rank@1 on the MassSpecGym formula subset vs 11.85% for JESTR. — [PMC12233093](https://pmc.ncbi.nlm.nih.gov/articles/PMC12233093/)
- The truth was absent from the candidate list in 22.70% (CV) and 17.29% (independent) of COSMIC's data. — [PMC8926923](https://pmc.ncbi.nlm.nih.gov/articles/PMC8926923/)

### Inferences
- Average share per rank across ranks 2-5 = (Hit@5 - Hit@1) / 4: MIST on MassSpecGym 5.1 pts; JESTR on NIST20 5.3 pts; JESTR on NPLIB1 8.9 pts. If rank 2 holds about 1.3-1.5x the average (typical decaying top-k curves; an assumption, not sourced), rank 2 holds about 7-13% of all queries. Divided by the rank-1 miss rate (61-85%), that gives P(r2 | r1 wrong) of about 10-20%.
- Unconditionally, P(r2 true) is about 7-13% against P(r1 true) of 15-46%, so a random swap loses badly. The current unanimous rule must be selecting a subset where the odds flip. The fact that 30 swaps beat 15 says that subset is not yet exhausted.
- The user's own base rate can be measured exactly on the leak-free sim (sanpier holdout + 18k timsTOF held-out molecules). Read Hit@2 - Hit@1 there, and also P(r2 true) vs P(r1 true) within each vote-count bucket (4/4, 3/4 + both simulators, and so on). This is the direct replacement for the missing literature number.

### Gaps
- No paper found reports Hit@2 or Hit@3 for MS/MS retrieval, and none reports P(truth at r2 | r1 wrong).
- The CASMI 2022 results were not checked for rank-2 rates.

## Q4. Practical rules: margin threshold vs fixed budget, per-group caps, spectral entropy or explained intensity as swap features

### Takeaway
Rank candidate swaps by an estimate of P(r2) - P(r1) built from graded votes and margins, not a hard unanimity gate. Grow the budget until the held-out net gain flattens, or replace the budget with a conformal or BH threshold calibrated on the sim. Weight simulator agreement above extra neural agreement. Drop spectral entropy and explained intensity as primary features.

### Cited Findings
- Top-two margin is a scale-invariant confidence measure. — [TMLR 2024](https://arxiv.org/html/2405.05160v1)
- The runner-up gap and the candidate count matter most in MS confidence; tree score and fingerprint quality are near zero. — [PMC8926923](https://pmc.ncbi.nlm.nih.gov/articles/PMC8926923/)
- Feature-aware reordering beats monotone recalibration. — [arXiv 2510.20242](https://arxiv.org/abs/2510.20242)
- Conformal selection plus BH controls FDR over a selected set (here, "bad swaps") using only a labelled calibration set, but with low power. NP-style variants raise power. — [arXiv 2502.16513](https://arxiv.org/html/2502.16513v1)
- Choosing between selective-prediction rules needs many labels. Certificates needed about 56-57% of the label pool on average, and a 20% label budget was ruled out in 96 of 108 conditions. Disagreement labels settled accuracy choices but not risk-coverage choices. — [Kuboyama, arXiv 2609.18622](https://arxiv.org/abs/2609.18622)
- Agreement as a correctness signal degrades when errors are correlated. — [arXiv 2603.06612](https://arxiv.org/html/2603.06612)
- Selective (QPP-gated) processing tends to give only marginal and poorly transferable gains. — [arXiv 2504.01101](https://arxiv.org/abs/2504.01101v1)

### Inferences (candidate rules, ordered by expected value per effort)
1. **Graded vote instead of unanimity.** Let v_n be the number of neural models (0-4) and v_s the number of simulators (0-2) that prefer r2. Order pairs by (v_n + w*v_s, fused margin) with w > 1, because the simulators are the less correlated voters. New swaps of "the same kind" come from 3/4 neural + 2/2 simulators, and from 4/4 neural + 2/2 simulators where the fused margin is slightly negative. Check each bucket's net (#r2 true - #r1 true) on the sim before adding it.
2. **Budget from the net-gain curve, not a fixed number.** On the sim, sort pairs by the rule above and plot cumulative (#r2 true - #r1 true). The swap count should sit at the curve's peak, scaled by group size. Per-group caps make sense only if the peak position differs by group (adduct, instrument, class). Otherwise a global threshold on the score is cleaner and keeps easy groups from being starved or over-swapped.
3. **Small pairwise logistic model** (feature-aware calibrator per Rabanser and Papernot; pairwise per MS-AGG). Features: per-model margins (r2 - r1, z-scored per model), vote counts, fused gap, the base ranker's r1 - r3 gap, candidate pool size, Tanimoto(r1, r2), and the prior-only margin from a shuffled spectrum. Target: r2 true vs r1 true (drop pairs where neither is true). Keep it tiny (L2, about 10 features) given small data. Swap where p > 0.5 + margin. Use the sim for training and keep the LB for one confirmation only, because Kuboyama shows small label sets cannot reliably separate close rules.
4. **Conformal or BH threshold.** Compute a conformal p-value for "r1 is true" from the sim calibration pairs, then BH at q = 0.3-0.4. For top-1 accuracy, any swap set with a bad-swap rate below 50% is net positive, so q can be loose. This gives a data-driven count in place of 15 or 30.
5. **Spectrum-dependence filter.** Drop swaps whose r2 preference survives a shuffled or training-mean spectrum, since those are prior-driven (Xue et al.).
6. **Spectral entropy and explained intensity:** low priority as direct features (COSMIC weights near zero). They may still help as a query-difficulty modifier, for example in allowing swaps only on low-entropy, clean spectra where the simulators are reliable. That is untested.

### Gaps
- No source tests margin threshold vs fixed budget specifically for rank swaps. Rules 1-6 are inferences to validate on the clean sim.
- No evidence found on spectral entropy as a confidence feature in MS/MS structure retrieval specifically.
