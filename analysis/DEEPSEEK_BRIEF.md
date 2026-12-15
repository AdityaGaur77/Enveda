# Brief for a research agent: CASMI26, from 0.511 to 0.527

## The task
Kaggle code competition "Enveda CASMI 2026 - Molecule ID From Mass Spectra".
- Input: MS/MS spectra (mostly natural products, timsTOF, plant extracts).
- Output: up to 25 ranked SMILES per molecule.
- Metric: MRR@25 on the InChIKey first block (2D skeleton; stereo is ignored).
- Runs as a notebook with no internet and a 9 h limit. External data must be public; NIST data is not allowed.
- The public LB has about 125 molecules, so one molecule moving from rank 2 to rank 1 is about +0.004.
- Deadline 2026-12-14. 5 submissions per day.

## Where we are
- Best: 0.511 (`kaggle/a511-nist`, the public junlaii/alexchilton 0.511 notebook with NIST rows removed).
- Every public notebook is capped at 0.511. Gold line is about 0.524; top 20 needs about 0.527; #1 is 0.562.
- Measured rank profile: rank 1 alone = 0.440, ranks 2-5 add 0.037, ranks 6-25 add 0.001, ranks 26-50 add 0.000.
  So only rank 1 and ranks 2-5 matter.
- About 40-45% of hidden truths are in NO candidate list (class 3: in no database; must be generated).
- The visible test.parquet (400 molecules) is NOT the scored test. It copies train rows. Do not build on it.

## Closed: tried on the LB, no gain (do not propose again)
VT knob tuning (c1, kmax, fill, priors, neural weights), NP/APRIOR weights, NPL natural-product prior (0.346, then 0.506),
neighbour hook, GLACIER fine-tunes, extra neural seeds, MIST, REFMIS, TNPF, LOTUS / library counts, graft class-3
generator (5 variants, 0.505-0.509), negative-mode MetFrag-lite, UNIQ after VT, exact-formula filters,
vendor-catalog tiers, wide 55.9M PubChem pool, RR8 reranker over the full list (0.455), self-calibration guard.
Pattern: every re-ranker that won offline LOST on the LB. Structural add-ons gained about +0.004 each.

## What we need from you
1. Ideas that differ in KIND from the closed list and can plausibly move >= 2-4 public molecules to rank 1.
   For each: the mechanism, evidence (paper, code, number), the data or models needed and whether they are public and
   allowed, effort in hours, GPU or not, and the main risk.
2. Focus areas we have NOT explored:
   - Structure generation conditioned on the spectrum (e.g. DiffMS, MADGEN, MSNovelist, Spec2Mol, test-time search),
     restricted to natural-product chemistry, for class 3.
   - Better rank-1 decisions using information the pipeline ignores: collision-energy series, multiple adducts of the
     same molecule, MS2 of in-source fragments, retention behaviour if any metadata exists.
   - Ensembles of DIFFERENT public pipelines at rank 1 (vote / agreement), which change the decision without a new model.
   - Anything top teams have hinted at in Kaggle discussions or write-ups of past CASMI contests (CASMI 2016/2017/2022).
3. If you write code: put it under `analysis/deepseek/`. Do not edit `kaggle/`, `HANDOFF.md` or any existing file.
   Do not push to Kaggle or submit. Do not use any Kaggle account.

## Useful files (read-only)
- `HANDOFF.md`: the full log (long). Start at "START HERE (state at 2026-11-25" and read to the end.
- `kaggle/a511-nist/casmi26-a511-nist.ipynb`: the current best notebook.
- `ref_notebooks/`: pulled public notebooks. `ref_notebooks/dec_vt_core.py`, `dec_vt_runner.py`: decoded VT code.
- Data: `data/train.parquet` (2.5M spectra with SMILES), `data/test.parquet`.

## Output
A short report (<= 800 words): a ranked table of ideas, then the one you would do first, with a 5-step plan.
Say plainly if you think +0.016 is unlikely, and why.
