# Outside idea: score the collision-energy movie

**Recommendation: test a collision-energy response signature (CERS) on the p521 candidate lists.** It is a ranker feature, not a new candidate generator. The current pipeline has multiple spectra at different collision energies and already uses CE-aware models, but it mostly reduces each candidate's evidence to scores averaged across spectra. CERS would preserve how individual fragments appear and fade as energy rises. That curve can separate same-formula isomers even when their pooled spectra look alike.

The requested `analysis/OUTSIDE_BRIEF.md` is not present in this checkout (I searched the workspace). I used the project handoff and experiment log as the brief: current best is p521 at 0.521; the hard part is same-formula ranking, and small fusion or weight changes have repeatedly failed to transfer to the public score.

## Defaults rejected

| Default | Why it is not my first bet here |
|---|---|
| Tune another fusion weight or rank prior | The p514 sweep around ICEBERG/GLACIER and several prior variants produced ties or losses; a score-scale change adds no new evidence. |
| Add another generic spectrum model | The spectral-model ensemble and test-time adaptation attempts were flat or harmful, while the competition error analysis says most errors are same-formula isomers. |
| Expand the candidate library or generate more structures | This can help only when the answer is missing. The largest error bucket is candidate ordering, and broad candidate expansion risks crowding out a correct rank-1 answer. |

## The idea

Treat the stepped collision-energy spectra as a short fragmentation movie. For each candidate in the frozen top 25, predict spectra at the query's measured collision energies with the existing forward model. Align predicted and observed fragment peaks by m/z, then calculate a small set of energy-profile features:

- per-fragment intensity trajectory across energy, after normalizing each spectrum;
- energy where each fragment first becomes detectable and energy of maximum intensity;
- precursor-survival curve and the relative timing of major neutral-loss channels;
- agreement of those shapes between predicted and observed profiles, in addition to ordinary per-CE cosine.

Use these as a candidate-pair feature in a small, regularized ranker. Do not replace the incumbent scores wholesale. Apply the learned correction only within same-formula groups and only when at least three distinct collision energies are available; preserve the current rank-1 candidate unless the profile margin clears a pre-set threshold. This targets the project's dominant error type while limiting flips on weak evidence.

## Why it fits this competition

Collision energy is already recorded in the query spectra and modeled by the current scorers. The unused part is the *change* in fragment evidence across energies: averaging can retain a fragment match while discarding whether it appears early or only after the precursor has largely broken apart. Fragment appearance thresholds and breakdown-curve shapes are established analytical signals for isomer differentiation. A recent 2026 study specifically reports energy-resolved LC-MS/MS distinguishing caffeoylquinic-acid positional isomers, with low-energy fragments carrying position-specific evidence; broader ER-MS work describes structure-dependent breakdown curves.

This is a better fit than adding a generic network or prior because the project's hard cases are same-formula isomers and the hidden set is timsTOF. The report's documented per-CE GLACIER experiment compared merged per-energy predictions with a mean-energy prediction and was essentially flat (0.7072 vs 0.7082). That does **not** test profile shape: it still collapsed each candidate to a single aggregate similarity. CERS asks whether the trajectory contains information that scalar fusion discarded.

## Smallest fair experiment

1. Freeze p521's candidate sets. Build held-out examples with at least three measured energies, grouping by molecule so spectra from one molecule never land on both sides of a split. Exclude every query's own InChIKey-14 from retrieval/training sources and use a scaffold-held-out split for the ranker.
2. Compare three locked arms on the same queries: incumbent p521 order; existing per-CE forward-model scores fused as currently; CERS features added to that same score. Report top-1 accuracy, MRR, and paired molecule-bootstrap 95% intervals, overall and on the timsTOF / same-formula-isomer slice.
3. First check whether CERS fixes different molecules than the incumbent model. Require positive paired MRR and top-1 intervals on held-out molecules, at least 2:1 fixes to breaks among rank-1 flips, and no loss on the single-energy fallback slice. Otherwise stop before building a notebook cell.
4. If it passes, add a fail-closed rank-1-only overlay. Missing energies, non-finite profile values, weak margins, or an incomplete candidate set must leave p521's output byte-identical.

The deciding signal is whether **fragment onset/order** helps on clean, held-out timsTOF isomers. If it only improves a mixed-source benchmark or mostly flips correct leaders, this is not a leaderboard idea.

## Why this is not just “use collision energy”

The project already supplies CE metadata to neural models, and it already tested averaging forward-model predictions across collision energies. CERS preserves cross-energy *shape* per fragment as an explicit feature; that is the untested difference. The idea could fit other tandem-MS projects, but it fits this one specifically because the data contain stepped energies, the scoring gap is isomer ordering, and the current score path compresses multiple spectra into scalar candidate scores.

## Research

- Zhang et al., “Optimized normalized collision energy and characteristic ion fragments for LC-MS/MS identification of caffeoylquinic acid isomers using cosine similarity,” *Talanta* (2026). [Article page](https://www.sciencedirect.com/science/article/pii/S0039914026005047)
- “Energy Resolved Mass Spectrometry for Interoperable Non-resonant Collisional Spectra in Metabolomics,” *Journal of the American Society for Mass Spectrometry* (2023). [Article](https://pubs.acs.org/doi/10.1021/jasms.3c00410)
- “Tandem mass spectrometry approaches for recognition of isomeric compounds mixtures,” review of energy-resolved breakdown curves and isomer-specific fragment abundance profiles. [Review](https://analyticalsciencejournals.onlinelibrary.wiley.com/doi/10.1002/mas.21757)
