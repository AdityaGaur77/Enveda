# R6 (scoring chat, 2026-12-10 late): arm a, FC widening, final picks, own idea. Nothing new to build.

Scripts: research/r1210/r6/ (arm_a_off.py, arm_a_off_mix.py, fc_widen.py, pick_plan.py, ionform.py).
Off-example lists = r5_scores_300/1000 + r8_tims_scores_300 (leak-free, not enveda-np-examples); 66 have all 4 neural scores.

## 1. Arm a (ICE-blind lists): keep the current max-margin rule

Arm a lists get their order from non-ICE stages, so the proxy order is independent of the 4 voters: z(san) + a * neural z-sum + noise
(a = 0.3 / 0.6 / 1.0 gives base MRR 0.26 / 0.34 / 0.43). Jitter = same count of random lists, random challenger.

| rule (cell 41 `_c2_neural`, arm a) | a=0.3 | a=0.6 | a=1.0 |
|---|---|---|---|
| A0 current: max agreed margin, same formula, 4/4 | 37 fires 7/7, **+4.5** (p95 -0.4) | 23 fires 4/3, **+2.1** (p95 -0.5) | 12 fires 1/1, +0.2 (p95 -0.2) |
| A5 nearest same-formula 4/4 (fewer truths pushed down) | +3.8 | +2.1 | +0.2 |
| A4 max margin, top 5 only | +2.6 | +2.1 | +0.2 |
| A1/A2 R* rank 2 only, 4/4 | 12 fires, +0.5 | 7 fires, +1.0 | 1 fire, 0 |
| A3 rank 2, 3/4 | +1.5 | +1.0 | -0.5 |

Result: off-example, A0 beats the jitter control at every leader quality and beats every R*-family rule. The R* (rank-2) rules have
little reach on ICE-blind lists, because the agreed isomer is rarely at rank 2. The claim "A0 loses on 2 benches" does not hold off-example.
The gain shrinks as the leader gets better (a=1.0, close to the real leader quality: +0.2), so a cap raise has no value (c30 tied).
**No change to arm a.**

## 2. FC rank-1 rule (cell 37 `_fc_evidence_order`): widening is a no-op; a stronger scale is not supported off-example

FC was replayed with the notebook formula. Priors came from local files (pool lsid/lpmid, LOTUS n_ref, pool src bits; non-pool keys = 0).
- The cap (`order[0] > 3` -> lock) never binds. The -log1p(i) position term already stops deep winners. Cap at 6 / 10 / no cap = **0 rank-1 changes** on all benches.
- Only a stronger scale moves anything. With `_FC_SCALE` 1.35 -> 1.7:
  - v69 (np-examples): 10 changes, 7/0, +4.1 units.
  - Off-example: 2 changes, 1/0, +0.5 (jitter p95 +0.45-0.50) = no evidence.
- FC itself is worth +25 units on v69 but only about +1 flip on the board (p531fa). The np-examples are famous, well-documented compounds, so v69 overstates FC about 20x.
  On that scale, 1.7 is worth about +0.001. **Do not spend a slot.**

## 3. Final picks for 12-14 (r14_pick.py model, unchanged; copy = p531s 0.531)

Estimated hidden rank-1 changes vs p531s: r2b 15 (arm b cap), r2d 30, r2w 30, r2x 45, sib 18, r2c 15 (+ neon17 re-sort of ranks 2-25).
P(private > copy) by the public score each probe gets (prior 'coin'; prior 'history' in parentheses for r2b):

| probe | 0.531 | 0.533 | 0.535 | 0.537 | 0.539 | 0.541 |
|---|---|---|---|---|---|---|
| **p531r2b (fixed, 0.535)** | | | **0.69** (0.32) | | | |
| p531r2d / r2w | 0.40 | 0.52 | 0.67 | 0.76 | 0.86 | 0.90 |
| p531r2x | 0.42 | 0.53 | 0.65 | 0.74 | 0.82 | 0.87 |
| p531sib | 0.36 | 0.49 | 0.69 | 0.78 | 0.89 | 0.93 |
| p531r2c | the tool's tail model treats a re-sort like outsider inserts (P~0). It is not valid for neon17. Read r2c as r2d-like on its rank-1 part only. |

The tool sets rho = 1 between probes on the same r2b base. All five contain r2b, so the second pick buys little hedge.
Plan per outcome (Kaggle keeps the better of the 2 picks):
- **A. One probe >= 0.537:** pick 1 = that probe (if r2x and a part tie, take r2x). Pick 2 = p531r2b, the smaller change set, as a guard if pick 1 is overfit to public.
- **B. Best probe = 0.535 (tie with r2b):** pick 1 = p531r2b. Pick 2 = the tied probe with the fewest extra changes (sib > r2w > r2d > r2x): same P(win), less private risk.
- **C. All probes <= 0.533:** pick 1 = p531r2b. Pick 2 = the best of them only if >= 0.533, else the best 0.531 tie that changes rank 1 (u6). Never the plain copy.
- **D. Two probes >= 0.537 from different parts (for example r2d and sib):** pick 1 = the higher one. Pick 2 = the other one, not r2b. Two different extra signals hedge better than a nested pair.

## 4. Own idea: ion-form fingerprint -> CLOSED (already in the notebook)

In the in-house protocol (enveda-180, 183k molecules), P(negative-mode spectrum | acidic group) = 0.88 vs 0.34 without one
(np-examples 0.80 vs 0.43). This is a strong chemistry signal, and 69% of test molecules are pos-only.
But the notebook already has it: cell 21 APRIOR (adduct-pattern classifier trained on enveda-180, ranks 2-25 only).
The board tested its rank-1 version: p531ak (KEEP1 off) = 0.526 (-0.005). So it is closed.
Also checked: base-peak intensity vs basic N / acidic group, AUC 0.50 / 0.43 = no signal.

Not done: SIB-T (R5, parked). No build, no push.
