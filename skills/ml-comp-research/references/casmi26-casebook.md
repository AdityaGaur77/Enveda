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