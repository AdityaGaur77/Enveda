# CASMI26 casebook: what moved the public and the private score

Kaggle "Enveda CASMI 2026": predict the structure (25 ranked SMILES) of 400 hidden molecules from MS/MS
spectra; metric MRR@25 on the InChIKey first block; ~125 molecules public, ~275 private. Code competition,
internet off, 9 h, 5 submissions a day. Our final: public 0.543 (rank 99 / 7,425), private 0.373.
"pub" and "pri" below are the two board scores of the same submission. One public flip = 0.008.

## Ideas whose private score agreed with a good offline judge

| Change | Offline judge said | pub | pri | Lesson |
|---|---|---|---|---|
| Fine-tune GLACIER (spectrum simulator) on in-domain timsTOF + NP library spectra, ensemble with stock | holdout + panel: better | 0.441-0.453 | **0.374-0.379** (best of the whole project) | training a component on the test domain was the biggest real gain |
| ICE/GL fusion weights from a leak-free bench (p514-lam0585) | GO | 0.509 (-0.005) | **0.372 (+0.007)** | we dropped it because of a 0.6-flip public loss |
| 4-of-4 neural agreement rank-1/2 swap (r13_fx -> r2b -> r2w -> wcap) | error anatomy: 80% of MRR loss = truth at rank 2-5 | 0.531 -> 0.543 | 0.364 -> 0.373 | our only own idea that gained on private in December |
| Keep negative-only lists in the swap (p531pos test) | subquery bench: removing them nets -12 | -0.004 | -0.002 | bench and board agreed |
| Popularity promote of same-formula isomers (p524pop) | clean bench: -0.078; a biased judge: +0.21 | -0.064 | -0.025 | the clean bench was right; the biased judge (built on very popular molecules) was wrong |

## Public-board winners that were private losers or ties

| Change | pub | pri |
|---|---|---|
| Switch base to a copied public notebook (p464, Oct 26) from our own GLACIER ensemble | +0.017 | **-0.018** |
| Copy chain of top public notebooks p464 -> p531s (Oct 26 - Dec 8) | +0.061 | +0.006 |
| ICEBERG coverage tuning, many knob sweeps (Oct) | +-0.01 moves | mostly flat |
| Arm-b swap caps 15 -> 30 -> 50 -> no cap, guards, hail marys (Dec 12-14, 20 submissions) | 0.531-0.543 | 0.364-0.373, ties |

## Public-board losers that were private ties or wins

| Change | pub | pri |
|---|---|---|
| Replace stock GLACIER with our clean fine-tune ftA on the 0.480 base | -0.012 | 0.000 |
| Neon17 tail re-order of ranks 2-25 on top of wcap (p531wcn) | 0.000 | **+0.006** (0.379, best December) |
| ICE/GL lambdas (above) | -0.005 | +0.007 |

## Ideas that failed everywhere (keep as a no-go list for spectra-to-structure work)

- Adding popularity / natural-product / vendor priors on top of a pipeline that already has one (-0.004 to -0.064).
- Deep PubChem same-formula rescoring inserting outsiders at ranks 2/4/6 (-0.013 public, -0.011 private):
  the bench priced rescue on random held-out molecules; the board only pays on truths the pipeline missed.
- Group votes across molecules ("E1": -0.067 public, -0.036 private), network swaps between linked test spectra
  and example-twin swaps (public 0.527-0.531, private 0.362-0.364: no gain over the copied base), synthetic-spectra
  augmentation of the scorer (holdout MRR 0.660 -> 0.536).
- De novo generation (0/64 exact), class-3 "graft" generator (ties), MIST/FRIGID fingerprint rescoring (ties or worse).
- Small-peak removal, peak-count changes, extra neural seeds, more GLACIER weight.

## Where the error was (the analysis that produced the one December win)

On a leak-free bench: ~35-40% of truths absent from the 25-list (lost in same-mass crowds of 60-100+
isomers, not wrong mass or adduct); of the remaining MRR loss ~80% was truth at rank 2-5, nearly always a
same-formula isomer. Within that, a ring-closed form vs its open-chain isomer was the one pattern with
support (CP ranks the closed form #1). Error anatomy first, rule second.

## The private winner (added Dec 15, unverified)

MarvinTMB: 0.509 private from public rank 2,453. Custom models (forward fragmentation DAG, a side-by-side isomer
comparer, tree cross-attention), a de novo SMILES writer for catalogue misses, an absence gate, and no hand rules
(no shields, locks, swap margins, ppm reorder, membership, NP-likeness or popularity). He treated eval as a guide and
deleted narrative docs so agents read the code. Code: github.com/CarsonBurke/casmi.

## Places 2, 3, 4 and 6 (write-ups, Dec 14-15)

| Place | Private | Core | Public vs private lesson |
|---|---|---|---|
| 2 (Johnny Lee, Beaachcities) | 0.486 | Fine-tuned GLACIER on ~1.4M real spectra -> simulated 29M spectra for 6M NP-like structures -> trained FPNet and 4 spectrum-to-SMILES models (spectrum encoder + Qwen3.5-0.8B, formula first, then SMILES) | Dropped their 0.569 public fusion with the public notebook stack (0.427 private). All fusions with that stack: 0.36-0.45 private |
| 3 (Camaro) | 0.473 | Leak-free 3-class composite CV; 6 scorers; set rankers with pairwise candidate-similarity attention; isomer "duel" models re-rank the top 25 | Raising the 80-channel pair features 0 -> 100%: CV and private up, public down. Rejected PubChem citation counts (+0.035 CV) on principle |
| 4 (Jensen's mole(cule)s) | 0.465 | 7 scoring families -> LightGBM/XGBoost ranker -> gated rankers (DB head vs generated head) -> 4 two-way transformers (peaks->structure and structure->peaks) re-rank isomers | Conservative blend was +0.011 private over the pick; a 0.002 public lead decided it |
| 6 (Kamil Machalica) | 0.455 (0.483 unpicked) | Contrastive spectrum-structure encoder, analog-conditioned SMILES writers, 3 "inverse judges" (writer score with peaks minus without peaks) | Two picks at 98.1% rank-1 agreement; the diverse run was +0.028 |

What every top team shared and we did not have:
- **A structure generator** (de novo SMILES writer) next to database search. Ours stopped at 0/64 exact.
- **Models trained at scale on simulated spectra**, usually from a fine-tuned forward simulator. Our fine-tuned
  GLACIER was step 1 of 2nd place's pipeline; we stopped there.
- **A judge built per class**, with leak audits that changed verdicts (3rd: an 80-molecule isotope leak made a
  pretrained fingerprint model look good; a within-molecule feature-shuffle control caught such cases).
- **No popularity shortcuts.** Validation libraries are full of well-known molecules; the hidden set is not.
- **Guard rails, not rank rules:** protected lists kept byte-identical, new candidates scored without changing
  old scores, all-or-nothing fallback if a stage fails.

Small domain facts worth reuse: correct positive-mode timsTOF m/z by one electron mass (+0.00054858 Da;
3rd place: +0.003-0.004 public). Build the metric key in the metric's order: strip stereo, then canonical
tautomer, then InChIKey first block (4th place: the other order changed 0.52% of NP keys).

