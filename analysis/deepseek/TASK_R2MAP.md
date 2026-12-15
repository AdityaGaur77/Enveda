# Task: who writes rank 2? Find rank-2 "hedges" that waste the slot

Competition: Enveda CASMI 2026, MRR@25 (InChIKey first block). Rank 2 is worth 0.5, rank 3 0.33.
Notebook: `kaggle/a511-nist/casmi26-a511-nist.ipynb` (best, 0.511). Read `analysis/deepseek/r1map.md` and
`analysis/deepseek/extprec.md` first. Finding so far: the library "tier-2 hedge" puts hits with cosine in
[0.72, 0.80) at rank 2, but such hits are almost never right (extprec.md) - so it may push a better rank 2 down.

## Steps
1. List every code path that can put a NEW candidate at rank 2 (or 2-3), or keep a demoted leader at rank 2:
   cell index, gate, thresholds, audit json name. Examples: EXTLIB_TIER2_TAU hedge, VT tier (c, fill), NPX swap
   (old leader to rank 2?), mass rule, E180X, dual-mode sync, FR 3-25, P5 tail. Order of the cells matters.
2. For each, find any measured precision in HANDOFF.md / analysis/ / analysis/deepseek/ and say if leak-free.
3. Name at most 2 rank-2 writers that look like wasted slots, with the exact old/new text to switch them off or
   tighten them, and the expected effect (gain = P(old rank 2 right) - P(new rank 2 right), times 0.5 x share).
4. Write `analysis/deepseek/r2map.md`.

## Rules
- Create files only under `analysis/deepseek/`. Edit nothing else. No Kaggle, no web, no push/submit.
- Python: `py -3.11 -I -X utf8`. Reply at the end with a 10-line summary.
