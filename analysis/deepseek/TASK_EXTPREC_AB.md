# Task: extprec for the libraries our best notebook really uses (Sources A and B)

You wrote `analysis/deepseek/extprec.md` / `extprec.py` for Source C (extlib2). Result on the leaderboard since:
turning Source C on at EXTLIB_TAU 0.78 scored **0.490** (best 0.511), so weak library hits really hurt.
Our best notebook (`kaggle/a511-nist/casmi26-a511-nist.ipynb`, cell 27 `_apex_extlib_overlay`) uses Source A and
Source B only, at EXTLIB_TAU 0.80 (rank 1) and EXTLIB_TIER2_TAU 0.72 (hits in [0.72, 0.80) go to rank 2).
We are now testing TAU 0.88 + 1% floor, and no tier-2 band, on the leaderboard.

## Data
- Source A: `ext/extlibA/` (ext_meta.parquet, ext_mz.npy, ext_in.npy; see how cell 27 reads them, incl. the NIST
  filter on `source_library`; drop NIST rows).
- Source B: the MassBank harmonized library; find how cell 27 loads it (glob pattern) and the local copy under
  `ext/massbank/` (check the columns match; if not, say so and do Source A only).
- Queries and leak-free subset: exactly as in your extprec.py.

## Steps
1. Reuse extprec.py; add Sources A and B with the cell's exact loading and peak logic.
2. Same tables as before (precision per band, n hits, coverage), for A, B and A+B, base and 1% floor, all
   molecules and the leak-free subset.
3. Key answers: precision in [0.72, 0.80) (the rank-2 hedge band: worth keeping only if precision > the chance
   our current rank 2 is right, ~0.08) and in [0.80, 0.88) (rank 1: worth it only above ~0.44).
4. Write `analysis/deepseek/extprec_ab.md` with a clear verdict for TAU and TIER2_TAU on A+B.

## Rules
- Create files only under `analysis/deepseek/`. Edit nothing else. No Kaggle, no web, no push/submit.
- Python: `py -3.14 -X utf8`. Keep runtime under 1.5 hours. Reply at the end with a 10-line summary.
