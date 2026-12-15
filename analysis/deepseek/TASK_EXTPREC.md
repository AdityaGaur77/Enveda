# Task: how often is an external-library direct hit right, per cosine band?

Competition: Enveda CASMI 2026 (MRR@25, InChIKey first block). Read `analysis/DEEPSEEK_BRIEF.md` first.
Our notebook's Stage 7 (`kaggle/a511-nist/casmi26-a511-nist.ipynb`, code cell containing `_apex_extlib_overlay`)
matches each test spectrum against external library spectra. If the best cosine >= EXTLIB_TAU (0.80 now; we are
testing 0.78 and 0.72) and the mass fits, the library structure goes to rank 1. Our pipeline's own rank 1 is right
only ~44% of the time, so a lower bar helps if hits in the lower band are right more often than that.

## Data
- Library: `ext/extlib2/` (ext2_meta.parquet, ext2_offsets.npy, ext2_mz_flat.npy, ext2_in_flat.npy; row i peaks =
  flat[offsets[i]:offsets[i+1]]). DROP rows whose `source` contains 'NIST' (rule).
- Queries: `data/train.parquet` (3 GB: pyarrow, only needed columns), timsTOF rows (enveda-180). Truth key = the
  scorer key (RemoveStereochemistry -> rdMolStandardize TautomerEnumerator().Canonicalize -> InChIKey[:14]).
- Leak-free subset: molecules in the sanpier validation split (`ext/sanpier__casmi-spectrum-model-v1/**/molecules.parquet`,
  split == 'validation'). Report everything on all molecules AND on this subset.

## Steps
1. Copy the exact cosine / peak processing / mass gate / K_PEAKS logic of Stage 7 into
   `analysis/deepseek/extprec.py` (quote the cell lines you copied). Do not invent your own cosine.
2. Sample 3000 query molecules (seed 0; one spectrum per molecule, or all spectra with the max cosine per molecule
   as the notebook does - check which). For each: best library hit, its cosine, correct (= hit key == truth key).
3. Table: per band [0.90,1], [0.80,0.90), [0.78,0.80), [0.75,0.78), [0.72,0.75), [0.65,0.72): n hits, n correct,
   precision, and the share of query molecules whose truth is in the library at all.
4. Same table for two variants: (a) drop peaks < 1% of the base peak before the cosine; (b) sqrt intensities
   (only if Stage 7 does not already). Say which variant separates right from wrong hits best.
5. Verdict in `analysis/deepseek/extprec.md`: the best TAU (and tier-2 band) by expected gain, with the numbers.
   Expected gain per promoted molecule ~ (precision - 0.44) for moving a hit to rank 1.

## Rules
- Create files only under `analysis/deepseek/`. Edit nothing else. No Kaggle, no web, no push/submit.
- Python: `py -3.14 -X utf8` (rdkit, numpy, pandas, pyarrow). Keep runtime under 1 hour (subsample if needed).
- Reply at the end with a 10-line summary.
