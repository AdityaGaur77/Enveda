# Brief for an outside research agent: CASMI26, from 0.524 to gold (0.535+)

## The task
Kaggle code competition "Enveda CASMI 2026 - Molecule ID From Mass Spectra".
- Input: MS/MS spectra (mostly natural products, timsTOF, plant extracts).
- Output: up to 25 ranked SMILES per molecule.
- Metric: MRR@25 on the InChIKey first block, after tautomer canonicalisation, stereo removed.
- Runs as a Kaggle notebook: no internet, 9 h limit, T4 GPU. External data must be public. NIST data is not allowed.
- The public LB has about 125 molecules: one molecule from rank 2 to rank 1 is about +0.004.
- Deadline 2026-12-14. 5 submissions per day.

## Where we are (2026-12-05)
- Our best LB: 0.521 (`kaggle/p521`, a copy of a public notebook).
- Running now: copies of the new public 0.524 notebooks (`kaggle/p524`, `kaggle/p524sp`, `kaggle/p524ga`).
- Board: gold (about 22nd) 0.535, leader 0.573.
- All public notebooks share one pipeline: V66AG (two candidate engines + PubChem channel, two neural spectrum models,
  fragment/mass/network/library/natural-product layers, analog channel) + formula-consensus overlay + analog insert at
  rank 2 + ICEBERG/GLACIER forward-model rerank of same-formula isomers. Rank 1 is mostly locked.
- Board history (ref_notebooks/1203/*78-arms*, 217 LB scores): one-knob tweaks gave at most +0.006.
- About 40-45% of hidden truths are in NO candidate list (in no database; would need to be generated).
- Hidden test molecules have no close library relatives. Library-match ideas win offline and tie on the LB.
- The visible test.parquet is NOT the scored test. Do not build on it.

## Closed: tried, no LB gain (do not propose again)
VT knob tuning, NP/APRIOR weights, natural-product prior, GLACIER fine-tunes, extra neural seeds, MIST, graft class-3
generator, negative-mode MetFrag-lite, exact-formula filters, vendor-catalog tiers, wide PubChem pool, full-list reranker,
self-calibration guard, analog voting, ICE/GL fusion lambdas, vt2 virtual derivatives, and the an_* list in the
"Research closed" part of HANDOFF.md. Pattern: re-rankers that win offline lose on the LB.

## What we need from you
1. Ideas that differ in KIND from the public pipeline and the closed list, and can move 3+ public molecules to rank 1.
   For each: mechanism, evidence (paper, code, number), data/models needed and whether they are public, effort,
   GPU or not, main risk.
2. Areas we have not explored well: spectrum-conditioned structure generation for the 40% not in any database
   (DiffMS, MADGEN, MSNovelist, test-time search), restricted to natural-product chemistry; signals the pipeline
   ignores (collision-energy series, several adducts of one molecule, in-source fragments); what top teams hinted at in
   Kaggle discussions; write-ups of CASMI 2016/2017/2022 winners.
3. Code goes under `analysis/outside/`. Do not edit `kaggle/`, `HANDOFF.md` or existing files.
   Do not push to Kaggle, do not submit, do not use any Kaggle account.

## Useful files (read-only)
- `HANDOFF.md`: read only the first block ("START HERE (state at 2026-12-05)").
- `kaggle/p524/casmi26-p524.ipynb`: the 0.524 public notebook.
- `ref_notebooks/1205/`: the newest public notebooks. `analysis/deepseek/*.md`: past research reports.
- Data: `data/train.parquet` (2.5M spectra with SMILES).
- Leak-free test set: see `analysis/deepseek/an_xaudit.md` (v69-fair sim). Judge every idea there.

## Output
A short report (at most 800 words): a ranked table of ideas, then the one you would do first, with a 5-step plan.
Say plainly if you think +0.011 is unlikely, and why.
