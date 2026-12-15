IDEA

## Defaults rejected
- Sweep `C2_CAP`; rejected because cap changes how many lists move, not which eligible lists deserve slots, and jitter can mimic convex-MRR gains.
- Relax 4/4 agreement or `C2_LIB_GUARD`; rejected because p531s already prices `k-of-4`, library guard and cap; loosening eligibility is not a new test.
- Add popularity, analog, library, MetFrag or trained scorers; rejected because popularity promotion measured -0.064 on board, other families are closed, and p531s reuses existing scores.

## Step with most untested room
Public measurements: p524 0.524 → e160 0.526 (+0.002) → `TOP_NEIGHBOURS=12` 0.527 (+0.001) → neural rank-1 swap 0.531 (+0.004). The swap is the largest 0.524→0.531 step. p531s ships `C2_ARM='a'`, ICE-blind lists only, `C2_CAP=15`, `C2_LIB_GUARD=0.825`. `_c2_neural` returns `metric=agreed=min_k(z_k(challenger)-z_k(leader))` and `second=fused=sum_k λ_k(z_k(challenger)-z_k(leader))`; shipped sort is `out.sort(key=lambda e: (-e['metric'], -e['second'], e['mid']))`. Shipped arm-a `λ=(0.48,0.22,0.16,0.14)` for V10,V9,V7,V11. Arm b on ICE-covered lists is implemented but not applied in shipped p531s; p531m also ships `C2_ARM='a'`.

## One new test
**Spend cap slots by `fused`, not `min_k`, among lists already passing shipped 4/4.** Fork p531s; change only arm-a list sort to `out.sort(key=lambda e: (-e['second'], -e['metric'], e['mid']))`. Keep challenger choice, 4/4 trigger, same-formula/different-InChIKey-14, ICE-blind filter, swap mechanics and all other cells unchanged. Do not test arm b or cap increases.

Arms `A_min`, `A_fused`, `J`; disjoint md5 fit/test halves. Report per half tie-averaged ΔMRR@25, bootstrap CI, rank-1 W/L, fires. `A_fused` GO only if testΔ(`A_fused`)>testΔ(`A_min`), testΔ(`A_fused`)>testΔ(`J_fit_selected[A_fused]`), paired CIs exclude 0 against both; otherwise NO-GO.

**Jitter control, every arm:** grid `[0,.05,.1,.2,.3,.5,.8,1.2,2]`; ≥100 draws; independent standard-normal noise times λ added to finite scorer scores before `_c2_neural`; active key unchanged; cap top 15; λ fit-selected. `A_min`, `A_fused`, per-arm `J`, `J_fit_selected` all report; `J_fit_selected` for GO means `A_fused`.

**Why here:** p531s’s scarce slots currently prefer one weak scorer margin, although `_c2_neural` already computes `second` for every list. **Checks:** not generic; not merely another first knob; uses p531s’s exported `_C2_E160_STATE`, shipped `_C2_LAMS_A`, and existing instrumentation.

No Kaggle run/push/submit. No p531s arm output locally; Kaggle `ditygr/casmi26-p531s` was QUEUED. Numbers above are public/source-measured, not test results. Prior jitter calibration in `ideas3_dsv4f.md` (+0.0034 / +0.0006) is not evidence for `A_fused`.
