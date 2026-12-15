# Lessons from the BirdCLEF+ 2026 1st place write-up (Nikita Babych, "Noisy Student Meets Distillation")

Source: https://www.kaggle.com/competitions/birdclef-2026/writeups/1st-place-solution-noisy-student-meets-distillati
Summarized for transfer to other competitions; read the original for details.

| What the winner did | Why it matters for us | CASMI26 analogue we missed or under-used |
|---|---|---|
| Tuned training and post-processing on two validation splits shaped like the test domain (unseen-site split + max-coverage split, averaged), not by probing the board; validation-tuned settings beat board-tuned ones | the board is a small, selected-on sample | we had leak-free timsTOF benches (sanpier holdout) and still let 1-flip public moves overrule them |
| Treated shared notebooks as "often an overfit" and did not chase them | public top notebooks are selected on the public items | our Oct 26 - Dec 8 copy chain: +0.061 public, +0.006 private |
| Split the work: agents for software, the human for ideas and intuition from results | LLM agents reproduce what they were trained on | our helper fleet wrote 360 reports; one idea (4/4 swap) won |
| Distilled a strong pretrained teacher (Perch v2) into several backbones, then fine-tuned | cheap way to get a strong, diverse model family | we only fine-tuned GLACIER once; it was our best private result |
| Noisy-student self-training on unlabeled test-domain audio, with pseudo-label mass capped below real labels and injected into separate samples from the labeled test-domain data | uses the unlabeled hidden-domain inputs without letting noisy labels dominate | the 400 hidden spectra could have been used transductively for self-training a scorer; we tried only rule-based links |
| Diversity by design (different heads, label spaces, a genus-level specialist, a second teacher) because distilled models were too correlated | ensembles need different errors | a formula-level / scaffold-level "coarse label" scorer, analogous to the genus model, was never tried |
| Rank-transformed each pipeline before blending (different calibrations) | z-score or rank fusion is safer than raw scores | we did z-fusion; fine |
| Domain-specific priors only when supported by validation (site priors, Site-22 masking worth ~0.002) | small, validated priors are fine | our priors were mostly unvalidated and hurt |

## Questions to ask at the start of the next competition (from both projects)

1. What does the hidden test domain look like, and which labeled or unlabeled data come from it?
2. Can I build two validation splits that mimic it (unseen-group split + coverage split)? What is their noise?
3. Is there a strong pretrained teacher I can distill or fine-tune on the domain in week 1?
4. Can I self-train on the unlabeled test inputs (pseudo-labels capped, mixed carefully)?
5. Which coarse label (genus / formula / scaffold) could train a diverse specialist?
6. Which public notebooks are worth reading for components, not for their score?

## Places 2-5 (BirdCLEF+ 2026 write-ups, Jun 2026)

Sources: 2nd tennogh, 3rd kapenon, 4th Yiheng Wang / Starry / Tony Li, 5th jakkma (Kaggle write-ups).

| Pattern (how many of the top 5 did it) | Detail | Transfer rule |
|---|---|---|
| Reuse last year's top solution weights (4 of 5) | 4th: last year's 2nd-place XC backbones moved a single model 0.910 -> 0.928; their own pretraining from scratch on 814k clips was worse | Week 1: read past top write-ups of this or a similar comp and start from their released weights |
| Distill a foundation model (5 of 5) | Perch v2 as teacher. 5th: distillation was ~50% of his single-model gains | Find the domain's foundation model; distill or fine-tune it before any rule-writing |
| Pseudo-labels on unlabeled test-domain data (5 of 5) | 2nd: 5 rounds, 0.881 -> 0.938. 3rd: one round was enough. 4th: only teacher (Perch) labels helped; self-ensemble labels did not. 3rd sampled windows by 1/sqrt(site count) to cut site bias | Self-train on the unlabeled inputs; try the strongest teacher's labels first |
| Diversity beats single-model strength (5 of 5) | Different features (mel 128 vs 256), backbones, losses, recipes. 2nd skipped Perch KD in his own models to keep them uncorrelated; measured Spearman between members | Measure member correlation; add the member that is most different, not the best alone |
| Equal or simple weights (2nd, 3rd) | 2nd: equal-weight ensembles held on private; the ones that degraded were where he overweighted models | Do not tune blend weights on the board |
| Public notebooks as ensemble members, not as the base (2nd, 4th, 5th) | Public Perch / distilled-SED notebooks were added as one diverse member | A public notebook is one member of your ensemble |
| A specialist for a hard subgroup (1st, 2nd) | Insecta specialist: +0.002 to +0.004 | Find the worst subgroup in the error table; train a specialist only for it |
| Priors with shrinkage (3rd, 4th) | Site / hour priors pulled to the global mean by w = N/(N+K), added in logit space at weight 0.2 | Metadata priors need shrinkage and a small weight |
| Different post-processing per member (5th) | The same post-processing on every member hurt | Post-process where it was validated, not globally |
| Luck and final selection (5th, 4th) | "Many competitors had higher private submissions they did not select"; 4th picked its highest private by luck | Final pick is a real decision; use a sealed set, pick 2 different kinds |

## Board trust depends on the competition

BirdCLEF+ 2026 public and private agreed (our own account: public 0.950 / private 0.942 for the best picks, same order
across submissions). Most top-5 teams said their validation was unreliable and used the public board as the judge,
and it worked. CASMI26 was the opposite: ~125 public items, correlation 0.20. So "never trust the board" is wrong.
The rule is: **measure the board's noise on day 1 (`lb_noise.py`) and trust it in proportion.** Many test items,
many files per item, same domain as private -> the board is a fine judge. Few items or a different domain -> build
your own judge first.
