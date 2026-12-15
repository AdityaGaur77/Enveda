# CASMI26 research ledger, 2026-11-06 to 2026-11-09

This file records every idea from the 2026-11-06 to 11-09 research round. It covers ideas from 4 sources: Claude (this
repo's sessions), Codex/GPT-6 "Astra" and "Sol" reviews, and a DeepSeek v4 flash review. For each idea it gives the
proposal, the test, the numbers and the verdict. Short form of each result is also in `HANDOFF.md` (search "2026-11-08").

Competition: enveda-CASMI26-molecule-id-mass-spectra. Metric MRR@25. Public LB has about 125-130 molecules, and one
complete miss turned into rank 1 is worth about +0.008. Deadline 2026-12-14; team-merge deadline 2026-12-07.

## 1. Where we stand

| Item | Value |
|---|---|
| Our best public LB | **0.481**: `nn480-v2np` (ref 58122870) and `nn480-v2k` (ref 58122944) |
| Base notebook | public 0.480 neural ensemble, verbatim, with dataset `bgunshui/casmi26-scorer-v2-model` as the "ours" model (`nn480-v2`, ref 58105041 = 0.480) |
| LB top (2026-11-08) | 0.537 Shehab Alshehabi, 0.529 Oleksandr Parfionov, 0.525 Savko, 0.520 democat, 0.504 pikachu, 0.503 JTA |
| Gap to first | 0.056, about 7 reciprocal-rank units. This does NOT prove 7 missing molecules, or say what the leader does. |
| Recommended finals | 58122870 (0.481) + 57862013 (midx479, 0.479, different base) |

## 2. Leaderboard tests in this round

| Ref | Notebook | Change | Public LB |
|---|---|---|---|
| 58064731 | nn480-ctrl | control scorer, ran WITHOUT the bgunshui model | 0.474 |
| 58078188 | p482 | public 0.482 line verbatim (zz3t3rn41 copy, image changed to 37c6) | 0.461 |
| 58078225 | p482-glA | p482 + clean GLACIER ftA | 0.452 |
| 58105041 | nn480-v2 | 0.480 notebook + v2 model DATASET | **0.480** (model recovered) |
| 58122870 | nn480-v2np | + NP_W 0.12 | **0.481** |
| 58122944 | nn480-v2k | + SPEC_W 0.10, NP_W 0.12, LIB_HIT_GATE 0.78 | **0.481** |
| 58140664 / 58140714 | nn480-v2np20 / -v2np30 | NP_W 0.20 / 0.30 | 0.478 / 0.478 (worse; NP_W 0.12 is the peak) |
| 58143973 | nn480-probe1 | 0.481 lists, top 1 answer only | **0.440** (probe) |
| 58144575 | nn480-probe5 | 0.481 lists, top 5 answers only | **0.477** (probe) |

**Probe reading (2026-11-09):** 44% of public molecules are right at rank 1. Ranks 2-5 add 0.037 (about 10% of
molecules). Ranks 6-25 add only 0.004. About 40% of molecules are NOT in our top 25. Perfect ranking of what we
already find would add at most about +0.10, and moving ranks 2-5 to rank 1 at most about +0.06. The biggest pot is
the ~40% that is missing from our lists.

What this means:
- The v2 dataset model is as good as the deleted `bgunshui/casmi26-scorer-train-public` kernel model.
- The 0.482 knobs alone give +0.001. So the p482 loss (-0.019) comes from its other layers (mass prior and rank-1
  mass rule, RR8 isomer reranker, LOTUS backfill), or from a silent difference such as the changed docker image.
  The most we can get back from that line is about +0.002, so it is low priority.

## 3. Rank-profile probes (decide the next direction)

The probes reuse the exact 0.481 notebook, with one last cell that cuts each list:
- P1 = top 1 only. Score = exact share of molecules already right at rank 1.
- P5 = top 5 only.

| Bucket | Estimate | What it means |
|---|---|---|
| Rank 1 | P1 | a ranker cannot gain here |
| Ranks 2-5 | P5 - P1 | the mass a better ranker can win |
| Ranks 6-25 | 0.481 - P5 | needs a much stronger discriminator |
| Not in top 25 | about 1 - 0.60 (third-party shuffle probe; SE about 0.09) | needs new candidates |

Each probe has a standard error of about 0.04 at N of about 130.

Reading guide:
- P1 of 0.45 or more: ranking is done, so work on recall and generation.
- P1 of 0.33-0.40 with real mass at ranks 2-5: the whole-order reranker deserves one LB test.
- P1 under 0.30: recall dominates.

Notebooks: `kaggle/nn480-probe1`, `kaggle/nn480-probe5`.

## 4. Ideas tested this round (all offline unless stated)

| # | Idea | Source | Result | Verdict |
|---|---|---|---|---|
| 1 | Synthetic GLACIER spectra to train the neural scorer | Claude | top-1 0.206 -> 0.169; holdout MRR 0.660 -> 0.536 | Closed |
| 2 | Negative-mode isomer evidence (MetFrag-lite / LightGBM on [M-H]-) | Claude | +0.05..0.07 MRR only on negative-only NP molecules (n=186); about 0 with both polarities; only 29/400 molecules are negative-only, so the LB effect is about +0.004 | Too small; keep as an add-on |
| 3 | Set-level chemotaxonomy (joint LOTUS organism co-occurrence) | Claude | all gain = per-molecule "has a LOTUS link" prior (already failed on the LB); joint term -0.002 (panel), -0.03..-0.05 (hardbench); even the oracle hurt | Closed |
| 4 | SpecBridge (DreaMS -> ChemBERTa space; MIT weights from Zenodo 18357418) | literature scan | alone MRR 0.11-0.21 vs control 0.35; in fusion -0.01..-0.13 | Closed |
| 5 | Kaggle discussion pages (read through Claude in Chrome) | Claude | best MetFrag-lite config already in nn480; offline gains under about 0.03 are invisible on the LB; host says "many molecules whose structures have not been previously described" | No new lever |
| 6 | EnvedaDark (226 dark NPs from MS2Mol) | Claude | no usable official release found | Not available now |
| 7 | Fingerprint twins (neural input = 2048-bit binary Morgan r2) | Codex Astra | 174/2,342 NP queries have a twin; oracle ceiling +0.007..0.010; tims stratum 0 twins; 151/162 residual pairs are lipids; spectra favour the twin 67 vs 36; realistic gain about +0.001 | Closed |
| 8 | Analog site-localization for ranking (where did it change?) | Codex Astra | C (site) vs B (analog similarity) +0.0001 [-0.006, +0.006] on 1,807 untouched molecules | Closed for ranking |
| 8b | Plain analog similarity (B) | side result of 8 | +0.021 [+0.012, +0.031] over the strong bench baseline | Lead; needs a full-pipeline test (the pipeline already has an analog channel) |
| 9 | External libraries (stardjyeah/casmi26-extlib, anhnamphamhoa/casmi26-extlib-compact) | DeepSeek | CC0 label wrong for MassBank rows; GNPS rows have no source IDs; 89% of GNPS rows copy train spectra with an isomeric label; 0/400 visible molecules match; false promotion on NP 27% at cos 0.85; net at most +0.001 | Closed |
| 10 | Metric-identity duplicates in our lists | DeepSeek | 0 of 300 slots | Closed |
| 11 | Salt forms | DeepSeek | 0 of 275,810 train structures contain "." | Closed |
| 12 | Calibrated-probability sort | DeepSeek | a monotone calibration of one score cannot change the order | Rejected (logic) |
| 13 | Near-tie arbitration at rank 1 | DeepSeek | already present (5-shield fragment rescore) | Not new |
| 14 | Cross-instrument transfer (timsTOF vs Orbitrap matched molecules) | Codex Sol | library match +0.009 [+0.001, +0.018] on the library class only (LB about +0.001); energy-aware and pair-model gains were a benchmark artefact; analog-parent Tanimoto regressor +0.042 (from matched peaks and mass difference, not from instrument transfer) | Closed; the parent regressor joins lead 8b |
| 15 | Pairwise fragmentation-path test (20/40/60 eV breakdown chains) | Codex Sol | path score dMRR 0.000 [-0.004, +0.004]; MetFrag-lite +0.0006; shuffling energy labels loses nothing; favours the truth only 42% when it is at rank 2 | Closed |
| 16 | NP_W knob (0.02 -> 0.12) | Claude | LB 0.481 (+0.001); NP_W 0.20 and 0.30 both 0.478 | Keep 0.12; knob closed |

Main pattern: every new fragment, similarity or library signal adds about 0, because the 0.48 pipeline already
carries the same evidence.

## 5. Ideas proposed but not yet tested

| Idea | Source | Status / condition |
|---|---|---|
| Closed-loop candidate-conditioned isomer discriminator (cross-encoder trained on the pipeline's own top-10 false same-formula candidates) | Codex (Friday review) | The hardbench LightGBM reranker is its cheap first form: 0.718 vs 0.634 whole order, but only +0.003 inside the RR8 rail, and worse than RR8 on the tims stratum (-0.019). Needs a GLACIER-inclusive baseline. Test only if the probes show mass at ranks 2-5. |
| Precision-gated analog-edit generator (writes only to slots 18-25; needs 2 independent parents and 2 or more shifted-fragment pairs) | DeepSeek | Test if the probes show that most missing mass is "not in top 25". Earlier lesson: more parents (6 -> 20) lowered the LB (0.473 -> 0.463). |
| Test-set spectral network for class 3 (edges need consistent shifted fragments in both directions) | DeepSeek | Gated on the probes. Note: a network rerank on simulation shards already hurt. |
| MARLIN de novo model (16.9% top-1 on NPLIB1 without a formula; CC BY-NC weights) | Codex Sol | Licence is OK: host edit of 17 Oct (thread 750330) allows open data with non-commercial terms. Check after the probes. |
| CE-trajectory similarity against measured reference spectra (deterministic, no training) | Codex Astra | Low priority: idea 15 showed that energy order carries almost no information. |
| FRIGID, FOAM | literature | Code and assets exist; transfer, cost and dependency risk. Lower priority. |
| GEMS, ModiStruct | literature | No verified usable release. |

## 6. Strategy notes

- **Offline-to-LB transfer.** Past offline gains have not shown on the public LB: RR8, ftA, nn2 seeds, synth, glens.
  The forum rule of thumb is that offline gains under about 0.03 on the full-list scale are invisible, because the
  SE of a difference between 2 submissions is about 0.016.
- **Team merge.** This is the fastest route past 0.50. It is legal until 2026-12-07 and cannot be undone. A merged
  team shares 5 submissions per UTC day. The user decides and sends the messages; one account only (ditygr).
- **Rules kept in force.** One Kaggle account (ditygr). Subagents work offline and never push, submit or upload. No
  pickles from external datasets. External-code pushes need the user's OK.

## 7. Files from this round

| Topic | Scripts | Outputs |
|---|---|---|
| Negative mode | analysis/negmode/neg_eval.py | work/negmode/neg_report.json |
| Co-occurrence | analysis/cooccur/cooccur.py, lift.py | work/cooccur/report.json, lift.json |
| SpecBridge | analysis/specbridge/*.py | work/specbridge/compare.out |
| Fingerprint twins | analysis/fptwins/fptwins.py | work/fptwins/report.json |
| Site localization | analysis/siteloc/*.py | work/siteloc/report_A.json, report_pilot_A.json |
| Extlib | analysis/extlib/*.py | work/extlib/gate_report.json |
| Cross-instrument | analysis/xinst/*.py | work/xinst/report_lib.json, report_analog.json |
| Fragment paths | analysis/fragpath/fragpath.py, evaluate.py | work/fragpath/report.json |
| Research notes | research/ideas_20261108/NOTES.md, research/envedadark/NOTES.md | |
| Probe notebooks | kaggle/nn480-probe1, kaggle/nn480-probe5 | |
| Codex review | C:/Users/adity/.codex/worktrees/313b/Enveda/RESEARCH_REVIEW_2026-11-08.md | |
