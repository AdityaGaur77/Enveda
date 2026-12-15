# AN_LIT — what winners of similar contests do that this one does not

## Defaults rejected

1. **Drop in SIRIUS/CSI:FingerID** (2016 runner-up, 2017 category-4 winner at 66/198 top-1, best on CASMI 2022 structures at 64/219). `an_iso75` already names it. Runtime is minutes per spectrum × 400 inside a 9 h box, and its ranking channel — predicted fingerprint against candidate — is the dot product the frozen pipeline already computes; only the fragmentation tree is new, and peak explanation is composition-level, measured identical on 34/34 same-formula pairs.
2. **GEMS Bernoulli fingerprint likelihood.** With z = logit q, Σ x·log q + (1−x)·log(1−q) differs from the shipped Σ x·z only by Σ log(1−q), constant within one molecule's list. It cannot reorder anything.
3. **Another late rerank gate or fusion weight.** 217 scored submissions, best one-knob gain +0.006; every public 0.520/0.524 notebook is this, applied "only where it helps".

## What the record shows

No top-team write-up exists yet (deadline 14 Dec), so the evidence is CASMI and the papers. Every CASMI winner ranks by a *predicted fingerprint*, not by spectral similarity. That line replaces the fingerprint model — the one thing this repo cannot retrain well on a T4 in 9 h — and adds no ranking power to our list.

| # | idea (source) | mechanism | needs | offline T4 9 h | closed? |
|---|---|---|---|---|---|
| 1 | **Consensus spectrum, then rank** — MVP, biorxiv 10.1101/2025.11.12.688047 (2025) | cluster peaks across all spectra of the molecule (CE, adduct, polarity) into one list, then rank once; formula-candidate rank@1 11.10→13.96 % | existing spectra + frozen FPNet A / npfree ranker | yes, minutes | no |
| 2 | **GEMS 2-switch edit search** — arxiv.org/abs/2610.23617 (2026) | formula- and valence-preserving bond edits, scored by fingerprint agreement plus multi-start consensus; Hit@1 29.64 % NPLIB1, 3.3 min | RDKit + candidate SMILES | yes | no, but **nothing to recover on the 75**: truth already ranks 2–5 in the 25, so only the multi-start tie-break is new |
| 3 | **IOKR output-kernel** — CASMI 2016 cat-2 winner | kernel ridge from fragmentation-tree kernel to fingerprint space; loses the 2017 cat-4 ranking to SIRIUS, 36 vs 66 top-1 | no maintained code; O(n²) over 2.5 M rows | no | no (infeasible) |
| 4 | **ModiFinder site localisation** — doi 10.1021/jasms.4c00061 (2024) | localise a modification from peaks that shift by Δmass between known and unknown spectra | an anchor spectrum | yes | no, but **mechanism void**: positional isomers have Δmass = 0, so nothing shifts |
| 5 | **LSM-MS2 embeddings** — arxiv.org/abs/2510.26715 (2025) | contrastive spectral embedding, +30 % top-1 on 61 constitutional isomers | weights not public | no | no (unavailable) |

Dropped as closed, not ranked: MS-AGG listwise aggregation (full-list reranker), AIMe/MS²KOSMOS predicted-spectrum index (wide pool + forward rerank), MIST-CF formula ranking (deployed), CASMI 2022 RT/CCS cues (no such column).

## The one to test first

Idea 1, and test the mechanism before the model.

1. **Stage 0 kill test (CPU, ~1 h).** On the 234 v69-fair molecules build a CE-consensus spectrum (10 ppm bins, keep bins seen in ≥2 spectra, intensity = mean √I). For each same-formula truth/impostor pair take peaks explained by only one side; compare their cross-CE prevalence. If truth-only peaks are not more prevalent, the wash-out story is false and the idea dies without a GPU run.
2. **Stage 1, only if the gap is positive.** Run the frozen FPNet A bank + `newranker_npfree` on the consensus list, add the score as channel `cs` to `work/out_v69-fair{0,1,2}/rank_rows.parquet`, rerank the shipped 25 by `fused_score + λ·z(cs)`.
3. **Judge** on the real top-25, tie-averaged MRR@25 (a tie block a..b gives each member rank (a+b)/2). Fit λ and the prevalence threshold on `md5(mid) & 1 == 0` only, freeze, then score the other half; paired bootstrap, 10,000 resamples.
4. **Pass bar:** test-half ΔMRR > 0 with the CI's lower bound above 0, ≥3 rank-1 fixes and ≤1 break (one public molecule ≈ 0.004).
5. Caveat: all 234 truths are pool members, so this judge cannot price ideas 1–2 on absence (hidden recall@25 is only 56–60 %).

+0.011 is unlikely from anything here. The winners' edge is a better fingerprint model or orthogonal data (RT, CCS, isotope, NIST); neither is available, so read idea 1 as a +0.002–0.006 bet with a wide interval.
