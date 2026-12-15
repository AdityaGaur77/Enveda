# R3_FOR_MAIN — next probes on the 0.535 base (p531r2b), research helper, 12-10

Script: research/r1210/r2/r2_ext.py (195 v69 bench, jitter control = same region, same fire count, random lists,
same move, 2000 draws; halves = md5(qk) mod 2). Units = sum of reciprocal-rank change (1 unit ~ +0.008 public).
Calibration: the bench priced r2b (V0) at +3.0 units / 11 fires; the board gave +0.004. One data point, same direction.

## Cynefin sort of where we stand (the user's framework)
- Clear (follow the steps): list hygiene, size/id_no checks: done, no more gain.
- Complicated (an expert/analysis knows): final picks, P(private > copy): r14_pick.py calculator.
- Complex (nobody knows until tried): which rank-1 swaps pay on hidden lists. Move = small, safe-to-fail probes
  that extend the ONE rule family the board just rewarded (rank-2 swap with neural agreement). This file.
- Chaotic: none.

## Bench results

| variant (all lib < 0.825, ICE-covered = has [M+H]+) | region | fires | resc / brk | gain | CI | jitter p95 / mean | halves |
|---|---|---|---|---|---|---|---|
| V0 = r2b: non-weak, 4/4 neural prefer rank 2 | 60 | 11 | 7 / 1 | +3.0 | [+0.5,+5.5] | +3.0 / +0.9 | +1.5 / +1.5 |
| **V2: non-weak, 3/4 vote** | 60 | 23 | 13 / 1 | **+6.0** | [+3.0,+9.5] | +4.5 / +1.9 | +2.5 / +3.5 |
| **V2 minus V0 (the extra 3/4 fires only)** | 60 | 12 | **6 / 0** | +3.0 | | mean +1.0 | +1.0 / +2.0 |
| **V1: weak (pos-only) lists, 4/4** | 66 | 7 | 5 / 1 | **+2.0** | [-0.5,+4.5] | +1.0 / -0.9 | +1.5 / +0.5 |
| V1w: weak lists, 3/4 vote | 66 | 20 | 9 / 7 | +1.0 | | mean -2.6 | NO: breaks 7 |
| V4: non-weak ICE-blind, 4/4 | 19 | 2 | 1 / 1 | 0.0 | | | no evidence |
| V5: lib >= 0.825 lists, 4/4 | 45 | 3 | | +1.0 | [0,+2.5] | +0.5 | too few |
| V3: rank 3 to rank 1 when it beats r1 and r2 | 129 | 5 | | -1.3 | | | NO |

Why V1 is now allowed: the board killed the kz550 premise (co3 tail fill on weak lists = -0.007, so weak lists DO
hold truths below rank 1). In weak lists the base rate favours rank 1 (jitter mean -0.9), so keep the strict 4/4 rule
there; 3/4 in weak lists breaks 7 right leaders.

## Probes (each = one change on kaggle/p531r2b, cell 41)

1. **p531r2v (3/4 vote, non-weak).** For arm 'b' only replace
   `not all(x > y for x, y in zip(rc, rl))` with `sum(x > y for x, y in zip(rc, rl)) < 3`; keep fused > 0;
   b cap 15 -> 30 (bench fire rate doubles: ~20 hidden fires). Bench: +3.0 extra units, 6/0, both halves positive.
2. **p531r2w (weak lists, 4/4).** In `sel`, also take weak b fires: store `nv = sum(x > y ...)` in each fire dict;
   `sel = fires[C2_ARM] + [x for x in fires['b'] if x['mid'] not in sets[C2_ARM] and (x.get('weak') is False or (x.get('weak') and x['nv'] == 4))][:30]`.
   Bench: +2.0 units, 5/1. Weaker evidence than 1 (CI low -0.5, half1 has 1 fire).
3. **p531r2vw = 1 + 2 stacked** (non-weak 3/4, weak 4/4, cap 30). Bench +8.0 units on 30 fires. Run only after 1 and 2 score, or use as a final-pick candidate.
4. Idea, not priced: cosmorin 0.532 (neon17 12-arch KEEP1 fusion of ranks 2-25, research/r1211/cosmorin) changes
   which candidate sits at rank 2. If it runs before cell 41, the r2b swap uses the 12-arch rank 2. Stack test
   = r2b + neon17 cell before cell 41. Two winners that touch the same slot: may add or cancel.

Order of slots: 1 first (strongest, same region as the board win), then 2, then 3 or 4.
Final picks: r2b (0.535) is now a pick candidate by itself; any of 1-3 that ties or beats 0.535 is the second.
