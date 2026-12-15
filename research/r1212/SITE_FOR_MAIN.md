# B_FOR_MAIN (research helper, 2026-12-11): cross-formula bench + broad research. One strong idea: SITE inside VT.

## 1. The strong idea: SITE = choose the attachment site of VT rows from shifted fragment peaks (ModiFinder-lite)

**Problem it fixes (known, measured, never addressed):**
- VT is the core stage (VT off = -0.037). Its rows are "parent + one edit at one site".
- The PS term (parent-spectrum evidence) rewards the right parent SERIES. Every site isomer of one parent gets the same PS score. analysis/deepseek/parent512.md says it plainly: PS answers "which series", not "which member of the series".
- R7 (research/r1211/R7_FOR_MAIN.md): when the truth was generated, the scorer picked the right site only ~12/64. Literature agrees: simulating every site and ranking by spectrum similarity is near-uniform (ModiFinder paper, JASMS 2024, CFM-ID baseline worse than random).

**Rule:** break the parent into fragments (1-2 bond cuts) and explain the parent's library peaks with them. A candidate site predicts which of those peaks move by the precursor shift in the query spectrum. Score = parent-peak weight x the query's intensity at the predicted position (shifted or not). Code: research/r1212/site_cell.py. It uses VT's own `ps_consensus` spectrum format and has a parity self-test. The patch text for `vt_core.score_one` is in its docstring.

**Leak-free bench** (R7 bench = sanpier holdout NP families, real train spectra, true parent B with its spectrum; 63 targets with >= 2 generated site isomers including the truth, median 16). Scripts: siteloc_r7.py, siteloc_stats.py.

| picks the right site at top-1 | sum over 63 | bootstrap 95% CI | half 0 / half 1 |
|---|---|---|---|
| random | 7.9 | 5.5-10.6 | 2.9 / 5.0 |
| SITE with a WRONG molecule's spectrum (control) | 13.9 | 9.7-18.5 | 6.8 / 7.1 |
| sanpier (leak-free neural scorer) | 15.0 | 9-22 | 4 / 11 |
| SITE alone | 20.9 (24.5 when unrelated rows are dropped) | 14.6-26.6 | 9.7 / 11.3 |
| **sanpier + 2 z(SITE)** | **25.0** | 17-33 | 10 / 15 |

- SITE minus control: CI [+0.7, +13.1]. (sanpier + SITE) minus sanpier: CI [+2, +14]. Both halves positive.
- Old NO-GO reconciled: the 11-08 siteloc pilot (C vs B 0.000) ranked general PubChem isomers with spectrum-retrieved analog parents (median Tanimoto to truth 0.36). SITE needs the VT setting: siblings of a RIGHT parent with a real spectrum. That is exactly the rows where PS > 0.

**Deploy (main decides; I did not touch kaggle/):**
- Where: `vt_core.score_one`, right after `prior = prior + _PS['w'] * pse`. For each parent pid with pse > 0 and >= 2 sibling rows (top 64 by s), add `site_w * z(SITE)` inside the sibling group. The z is mean-zero, so the series as a whole never moves. Only which sibling is first changes.
- Needs one new map in `_PS`: pid -> parent SMILES (from pool_meta, the runner already builds pk). [M+H]+ only (as benched).
- Knob: site_w. Bench: weight 2 vs 1 on z scale gave 25 vs 23. Start site_w = 1.0 x VT's in-group sd of s.
- Stacks with p531pst (PS-T adds confident test molecules as parents: more PS rows, so more sibling groups for SITE), AN2 analog inserts and NETSWAP DER rows (also "parent + edit" rows). Same function.
- Runtime: one fragment table per parent (cached), one substructure match per row. Cheap next to VT scoring.

**What I could not price:** hidden reach. The board saw PS on = +0.002 (0.510 -> 0.512), so PS-matched hidden molecules exist. If VT's rank-1 row is a sibling of a right parent on 10-30 hidden lists, and site accuracy goes ~15/63 -> ~25/63 (+16 points), that is ~+2-5 hidden rank-1 hits = +0.005..+0.012. That is the only idea this round with a measured mechanism gain of this size on a stage the board already proved.

## 2. Cross-formula bench (asked for): the wrong-formula bucket is ~14%, but cheap fixes fail

- Built: research/r1212/xf_pools.py (the other-formula rows of the same +-10 ppm window, median 1,500 rows, ~30 formulas). Scored with the 4 V-models (analysis/deepseek/work/xf_scores_300*.pkl; a second session ran the "rest" keys, merged = 108 of 111 molecules). Bench: research/r1212/a_xf.py.
- Order = neural + 0.25 z(pop), whole window (each sampled row weighted by window count / sample size):
  - The window's #1 has a **wrong formula on 13.9%** of molecules (12.0-14.8% across pop weight 0-0.5). The old 4.2% came from example lists.
  - 4 of 30 truths that are #1 within their own formula lose rank 1 to another formula (13%). A perfect formula call would fix those.
  - Truth rank with all formulas: rank 1 26, rank 2-5 4, rank 6-25 11, >25 15 (of 56 truths in the sample).
- FMAJ rule (swap to the window's most populated formula): NO-GO, 0 rescues, 1-13 breaks. On r5 the truth's formula is the most populated one only 14/56 times. That differs from the class-3 timsTOF windows in formula.md (70%).
- Lead, not priced: a real MS2 formula model as a soft per-formula feature. Literature (FACET preprint, NPLIB1, adduct known): FACET 0.86 top-1, MIST-CF 0.77 (MIT license, ~4 s/spectrum CPU), msbuddy 0.74. A hard filter at 86% would break more than it fixes. It would need an offline wheel on Kaggle.

## 3. Closed this round

- Joint network inference (research/r1212/jn_bench.py, R6 1,236-list linked bench): iterated N1C (K=2/4: +1.8/+1.2), mean-field ZODIAC-like (+1.5..+2.5), confidence-weighted Fusion (+3.0 = N1C) all at or below plain N1C (+3.0). Keep N1C as is.
- Literature (deep research, reports/Natural product MS2 rank one methods.md): pure de novo tops at ~9-14% exact top-1 on audited benchmarks (FRIGID). The only big audited lever there is edit-from-a-near-neighbour, which is VT's mechanism. No top-5 team has disclosed a method. SpectraAI (#10, 0.558) = forward model pretrained on MassSpecGym, fine-tuned on train.parquet.
- A_FOR_MAIN (earlier today): off-example misses are deep; RIGID NO-GO.

No push, no submit. kaggle/ untouched.
