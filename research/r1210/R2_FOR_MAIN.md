# R2_FOR_MAIN — rank-1 vs rank-2 swap (R*), re-gated on non-weak lists (12-10, research helper)

Scripts: research/r1210/r2/r2_nonweak.py, research/r1210/r2/r2_pairwise.py (bench = the 195 v69 NP lists of r13_fx).
Bench has no ExtLib flag, so here "weak" = all spectra positive (the cell_38 _weak_group polarity part).
No bigger leak-free bench with per-member V10/V9/CP/V11 scores exists in the repo: T7 used the same 195 lists;
r5_clean150 / r8 / the 18k sanpier holdout are pools without pipeline lists; V11 saw ~90% of train (leak on train sims).

## 1. Where R* fires on the bench (R* = swap 1<->2 when V10,V9,CP,V11 all prefer rank 2, lib < 0.825)

| subset | lists | fires | rescue | break | net units | 95% CI | jitter p95 |
|---|---|---|---|---|---|---|---|
| all | 195 | 21 | 14 | 3 | +5.5 | [+1.5, +9.5] | +2.0 |
| weak-like (pos only) | 84 | 8 | 6 | 1 | +2.5 | [0, +5.0] | +1.0 |
| non-weak (both + neg) | 111 | 13 | 8 | 2 | +3.0 | [0, +6.5] | +2.5 |
| non-weak, has [M+H]+ (= ICE-covered, arm b) | 87 | 11 | 7 | 1 | +3.0 | [+0.5, +6.0] | +2.5 |
| non-weak, no [M+H]+ (= ICE-blind, arm a) | 24 | 2 | 1 | 1 | 0.0 | [-1.5, +1.5] | +1.0 |

(net units = sum of reciprocal-rank change; 1 unit on the public ~124 = +0.008)

**Main finding: the bench gain of R* sits in ICE-COVERED mixed-polarity lists (arm b region). The ICE-blind
non-weak lists (arm a region) hold 2 fires, 1 rescue, 1 break = no evidence.**

## 2. Warning on kaggle/p531r2 as built

p531r2 changes arm a only: challenger := L[1] and weak fires dropped. That removes every max-margin swap of
p531s arm a (the board-proven +0.004; p531pos says that gain is on negative-only lists) and replaces it with
rank-2 swaps on ICE-blind non-weak lists, which fire ~2 of 24 times on the bench. Estimate on hidden: ~2 fires.
So p531r2 ~= "arm a off" + 2 fires -> expected ~0.527, not a gain. Do not spend a slot on it as is.

## 3. Proposed instead: p531r2b (one-change, additive)

Keep cell 41 arm a exactly as p531s (max-margin, cap 15). Add R* on the arm b region:
- In `_c2_neural`, for arm 'b' only: `same = [L[1]] if L[1] not in _C2_BAD else []` (rank-2 challenger).
  Keep the arm b `fused > 0` check (ICE+GL+neural must also prefer it: safety, T10 found covered leaders right often).
- Selection: `sel = fires['a'] + [e for e in fires['b'] if not e['weak'] and e['mid'] not in {x['mid'] for x in fires['a']}]`,
  arm b cap 15, lib guard 0.825 unchanged.
- Note: in p531r2 the weak filter runs AFTER the cap (`sel = [e for e in fires[C2_ARM] if not e.get('weak')]`), so weak
  lists use cap slots. Filter before the cap.

Hidden fire estimate (visible polarity as proxy: 97 both + 27 neg of 400; ~20% library lists):
~78 covered non-weak low-lib lists x 13% bench fire rate = ~10 hidden fires, ~3 public.

## 4. Board base-rate risk (the real doubt)

Bench non-weak low-lib lists have truth at rank 2 MORE often than rank 1 (30 vs 19). On the board the weak group has
rank 1 >= 5x rank 2 (kz550 reversal; with 3-decimal rounding the residual 0.001 allows rank 2-5 up to ~2-3% of all
lists). If non-weak lists on the board are also rank-1-heavy, every swap rule priced on this bench is inflated.
Break-even: R* non-weak (8 resc / 2 brk) stays positive while board r1:r2 odds are < 4x worse than the bench.
Evidence that non-weak lists DO hold rank 2-6 truths on the board: p531dp (-0.013, lib guard included neg/both lists)
and arm a's +0.004 on negative lists. Not proof.

## 5. Pairwise model (asked for)

Leave-one-out logistic P(rank 2 right | 4 margins, 4 leader z, lib, n_spec, has_mh, agree_n, polarity), trained on
lists with truth at rank 1 or 2. Non-weak, fixed 13 fires: 6 rescue / 0 break (R*: 8 / 2). Threshold 0.6:
+6.0 units vs label-shuffle control p95 +2.55. Top weights = small leader margins on V9/V10 (the R* signal), low lib,
mixed polarity. It is R* with a soft threshold; n = 135 training lists, so it does NOT beat R* robustly.
Do not ship the model; R* (4/4 neural) is the deployable form.

## Verdict

R* is real on the bench but small and not above the jitter p95 in the region that matters (CI low +0.5 vs p95 +2.5).
Board price ~0 to +0.004 public. Use: a final-pick variant (P(private > copy) maybe ~0.55-0.6), not a gold lever.
If one slot is used: p531r2b (section 3), not p531r2.

## 6. u6 vs r2b (main asked, 12-10; script research/r1210/r2/r2_vs_u6.py)

Region: ICE-covered (has [M+H]+), non-weak, lib < 0.825 bench lists (n = 60). The bench has no ICE/GL scores, so u6 is
modelled by its 4-neural part only (max-min-margin same-formula challenger, all 4 prefer it). This is an UPPER set
of u6 fires: the ICE+GL agreement can only remove fires.
Swap model = the cell 41 swap: [challenger, leader] + rest, so truths between rank 2 and the challenger's slot move down 1.

| rule | fires | rescue | break | truths pushed down | net units |
|---|---|---|---|---|---|
| r2b (rank-2 challenger, 4/4) | 11 | 7 | 1 | 0 | **+3.00** |
| u6 neural part (max-margin challenger) | 26 | 5 | 2 | 17 | **-0.22** |
| u6 on the 9 overlap lists | 9 | 3 | 1 | 5 | +0.33 |
| r2b on the same 9 overlap lists | 9 | 6 | 1 | 0 | +2.50 |

Overlap: 9 lists fire under both. Only 3 of them have the same challenger (the max-margin pick = rank 2).
17 lists are u6-only and 2 are r2b-only.
The bench prefers r2b. The u6 max-margin pick often sits deep (median slot ~9), so it rescues little and pushes
truths at ranks 2-8 down. The ICE+GL agreement in u6 may cut the bad fires, but the bench cannot see that.
If only one of the two gets a slot, take r2b.
