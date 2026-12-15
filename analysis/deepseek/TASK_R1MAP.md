# Task: map every rank-1 writer in our best notebook and find a mis-set gate

Competition: Enveda CASMI 2026 (MRR@25, InChIKey first block). Read `analysis/DEEPSEEK_BRIEF.md` first.
Rank 1 is ~0.44 of our 0.511, so rank-1 decisions matter most. Notebook: `kaggle/a511-nist/casmi26-a511-nist.ipynb`.

## Steps
1. Go through every code cell in run order. List every place that can change WHICH candidate is at rank 1
   (examples: mass rank-1 rule `MASS_LEAD_OFF/MASS_LIB_TAU`, Stage 7 extlib promotion `EXTLIB_TAU`, NPX head swap
   `_NPX_LEAD_MAX/_NPX_ALT_MIN`, E180X tier A, the VT tier `VT_RULE c1`, APRIOR, dual-mode sync, any others).
   For each: cell index, the gate (exact condition and thresholds), what replaces rank 1, and the audit json it
   writes (if any).
2. Order matters: a later writer can undo an earlier one. Write the order and which writers can override which.
3. For each writer, find any measured precision (how often its rank-1 change is right) in HANDOFF.md, analysis/
   and analysis/deepseek/ (grep the knob names). Say where the number comes from and if it was leak-free.
4. Pick at most 2 gates whose threshold looks mis-set given the numbers (e.g. a writer with measured precision far
   above 0.44 but a very strict gate, or the reverse). Give the exact old/new text for a string replace on the
   notebook, and the expected effect.
5. Write `analysis/deepseek/r1map.md`.

## Rules
- Create files only under `analysis/deepseek/`. Edit nothing else. No Kaggle, no web, no push/submit.
- Do not send repository content to web services. Python: `py -3.11 -I -X utf8`; `py -3.14 -X utf8` has rdkit.
- Reply at the end with a 10-line summary.
