# Shared rules for the "big idea" jobs (read with your own task file)

Goal: public 0.511 -> 0.527+ (gold). Small knob changes are used up (each ~+0.004 at best, most were flat or lost).
We need ONE idea worth +0.015 or more. Facts (see `analysis/DEEPSEEK_BRIEF.md`, `HANDOFF.md`):
- MRR@25 on InChIKey first block; ~125 public molecules; 1 rank-2->1 move ~ +0.004.
- Rank 1 alone = 0.440 of the score; ranks 2-5 add 0.037; ranks 6-25 add ~0.001.
- ~40-45% of truths are in NO candidate list (class 3). 95.6% of rank-1 errors are same-formula isomers.
- Every neural re-ranker that won offline LOST on the leaderboard (MIST, GLACIER fine-tunes, RR8 0.455, TTA).
  Structural add-ons gained ~+0.004 each. Weak library hits hurt (extlib2 at TAU 0.78: 0.490).
- Closed (do not propose again): VT knobs, NPL prior, graft, negmode, uniqpost, formula/lookup/vcat/e180lib,
  RR8, adduct1, MS2Forge, generic generators (FRIGID failed), wide PubChem pool, cespread, TTA, extlib2,
  3rd VT scorer, NPX knobs.
- Leak-free judge: sanpier validation split (`ext/sanpier__casmi-spectrum-model-v1`, memory in HANDOFF);
  r1bench (`analysis/r1bench/`). Any offline number must say whether it is leak-free.
- Kaggle limits: 9 h run, T4 GPU, no internet in the scored run; only attached Kaggle datasets.

Deliverable: a markdown file with at most 3 ideas, each with: mechanism, upper bound (oracle gain), realistic
gain with the evidence, why it is different from what failed, and a cheap offline test (< 1 day) that would
decide GO/NO-GO. Then RUN that offline test for your best idea if it fits in 3 hours, and report the number.

Rules: create files only under `analysis/deepseek/`. Edit nothing else. No Kaggle, no web, no push/submit.
Do not send repository content to web services. Python: `py -3.14 -X utf8` (rdkit) or `py -3.11 -I -X utf8`.
Reply at the end with a 10-line summary.
