# Task: measure the precision of 2 more rank-1 writers, the way extprec.md did for the library

You wrote `analysis/deepseek/r1map.md` (every rank-1 writer in `kaggle/a511-nist/casmi26-a511-nist.ipynb`).
DeepSeek's `analysis/deepseek/extprec.md` measured one writer (library direct hit) leak-free and found its
threshold too low; the leaderboard agreed (Source C at TAU 0.78: 0.490 vs best 0.511).
Leaderboard results since your map: APRIOR_KEEP1 False is being tested now.

## Steps
1. From r1map.md pick the 2 rank-1 writers that (a) fire most often and (b) have no leak-free precision number,
   and that can be simulated offline from local data (e.g. the mass rank-1 rule MASS_LEAD_OFF/MASS_LIB_TAU,
   E180X tier A, the NPX head swap). Say why you picked them.
2. For each: rebuild its gate offline with the notebook's exact code (quote the lines), on leak-free molecules
   (sanpier validation split, see extprec.md and `ext/sanpier__casmi-spectrum-model-v1`), and measure: how often it
   fires and how often its new rank 1 is right, per threshold value around the current one.
3. If a threshold sits clearly on the wrong side of break-even (~0.44 for rank 1), give the exact old/new text.
4. Write `analysis/deepseek/r1prec.md`.

## Rules
- Create files only under `analysis/deepseek/`. Edit nothing else. No Kaggle, no web, no push/submit.
- Python: `py -3.14 -X utf8` (rdkit) or `py -3.11 -I -X utf8`. Reply at the end with a 10-line summary.
