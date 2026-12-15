# TC: test-time calibration on the hidden set's library lists — NO-GO (2026-12-10, research session 0f90dc)

Verdict: **do not build p531tc.** Not built, nothing pushed.

## (2) What the notebook has at rerun (answered)
- cell 37 (e160) scores every list with >= 2 candidates (`_top25_by_mid`), library-protected lists included
  (`_LIB_GUARD = 0.825` only marks them). `_C2_E160_STATE` holds `_v10_out/_v9_out/_cp_out/_v11_out/_ice_out/_gl_out`
  for all of them. So in-set labels (library leaders) and their scores do exist.
- e160 step 6 is KEEP1: it never moves rank 1. The only neural rank-1 writer is cell 41 arm a (4/4 raw agree,
  ICE-blind, non-library, top 15 by min z gap). So TC can only act through that swap.

## (1) Offline test (analysis/deepseek/an_tc.py, an_tc_shift.py, an_tc_score.py; work/an_tc.json, an_tc_shift.json)
Bench: web1208 v69 real pipeline lists, 195 leak-free timsTOF molecules (artifact: truth always in list; 76 leaders right).
Two score sets on the same lists: CV checkpoints (models never saw them) and the deployed checkpoints of e160
(final V9/CP, V10 final+CV, V11 0.6 CV + 0.4 final), which trained on them = what library-matched hidden molecules
look like IF the scorers saw them.

**Memorization shift** (top-1 of the truth among same-formula list members, n 193):

| scorer | unseen (CV) | seen (deployed) |
|---|---|---|
| V10 | 0.192 | 0.415 |
| V9 | 0.171 | **0.585** |
| CP | 0.098 | 0.062 |
| V11 | 0.114 | 0.104 |
| e160 weights | 0.207 | 0.337 |

Arm-a fires on right leaders: unseen 22/76, seen 7/76 (null margins: median 0.17 vs 0.05, max 1.04 vs 3.44).

**Swap rules on the apply half (unseen scores), 200 random 50/50 splits, dMRR per molecule:**

| rule | null from unseen | null from seen | fires | W/L |
|---|---|---|---|---|
| R0 shipped (4/4, top 5.5%) | -0.0090 | -0.0090 | 5.0 | 0.47/1.66 |
| TC gate: margin > max null | -0.0063 | -0.0084 | 2.2 / 4.1 | 0.11/1.10, 0.26/1.34 |
| control: null from random lists | -0.0056 | -0.0027 | | |
| TC weights (fit on known-right leaders) | -0.0034 | -0.0129 | 1.6 / 8.2 | |

- TC never beats its own random-null control. With a seen null it is worse than the control.
- Weight fitting on known-right leaders picks V9 0.7-0.9 (the biggest memorizer) when the null is "seen".
  On unseen molecules V9 is weaker than V10. If hidden library molecules are in the scorers' training data,
  TC would steer the swap to the wrong scorer. If they are not, TC is still no better than random (left column).

## Side facts for the main session
- On this bench the shipped swap itself loses (0.47 wins vs 1.66 losses per 5 fires). r7_conf on bench_npc said the same
  (margin15 0W/1L). The board's +0.004 for the swap = about half of one rank-1 flip, so it is noise level.
  Two benches against one noisy board result: "swap off" is a P(private > copy) candidate, not a sure one.
- e160 fixed weights are already the best on unseen lists (0.207 vs V10 alone 0.192). Re-weighting is not the lever.
- The visible test molecules are all in train (research/r1210/visible_truth.pkl), so any check on the visible
  commit lists measures the SEEN regime. Do not calibrate anything on them.
