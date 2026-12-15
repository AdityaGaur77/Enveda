# R5 (scoring chat, 2026-12-10 late): transductive sibling swap (SIB-T). Verdict: PARK, do not build

Idea: swap rank 1 <-> 2 on lib<0.825 lists when rank 2 is a near-twin of the CURRENT rank-1 answer of a
spectral-network neighbour in the same test set (no np-examples needed, so no dependence on q).
Script: research/r1210/r2/sibt.py (+ sibt_overlap.py). Bench: 195 v69 lists, applied after r2b.
References = other lists' pipeline rank-1 answers (never truths). Edges = modified cosine, same polarity, >=4 matched peaks.

| refs | thr/gap | fires | rescue/break | gain | jitter p95 | shuffled-refs p95 |
|---|---|---|---|---|---|---|
| network nbrs (mcos>=0.6) | 0.6/0.2 | 6 | 4/0 | +2.0 | +1.5 | +0.53 |
| network nbrs (mcos>=0.6) | 0.7/0.2 | 5 | 3/0 | +1.5 | +1.0 | +0.50 |
| all other lists | 0.6/0.2 | 6 | 4/0 | +2.0 | +1.5 | +2.0 (no family signal) |
| confident lists only (lib>=0.825) | 0.7/0.2 | 0 | - | 0 | - | - |

Good: the network-gated version beats the shuffled-reference control (+2.0 vs p95 +0.5), halves +1.0/+1.0, 0 breaks.
So pipeline answers of spectral neighbours carry real family signal.

Why park:
1. 4 of its 6 fires are SIB fires (Graphify chat). SIB + SIB-T union = +4.0 vs SIB alone +3.5. Net new = +0.5 unit (~1 molecule).
2. It is the same signal N1C already uses: cell_16 `_dl1` scores every candidate by Tanimoto to neighbours' top-5
   (weight cos^4, LAM 0.35). SIB-T is only a hard-gated, max-not-sum dose of N1C on ranks 1/2. Nov offline: stronger N1C doses hurt.
3. Confidence-gated refs fire 0 times, so the "confident sibling vouches" version has no reach.
If main ever wants a transductive probe (idea #5 in MAIN_RESEARCH_1211), "N1C hard swap on rank 1/2" is that probe; this file is its bench price.

Also closed this round (already done by others, not rerun): neutral-loss gates (analysis/deepseek/an_loss.md NO-GO),
substitution-pattern prior (an_subpat.md NO-GO).
