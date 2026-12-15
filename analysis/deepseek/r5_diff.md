IDEA

# R5_DIFF p524→p531s/p531m (p531m: 23 markdown cells, code as below)

## Defaults rejected

Checks: another project? most first? why HERE.
1. **Text-diff notebooks.** ✓✓ HERE: p531 payload is base64-packed; only per-cell shas show `TOP_NEIGHBOURS 8→12`.
2. **Trust headers.** ✓✓ HERE: they sell the swap as +0.004, never the e160 guard where loss hides.
3. **Quote board deltas.** ✓✓ HERE: MRR@25 convex in rank, jitter alone buys +0.003; deltas in that band aren't evidence.

## Changed cells

| p524 | p531s/p531m | does | knobs | cost |
|---|---|---|---|---|
| 32 | 32/45 | `analog_core.py`: only `TOP_NEIGHBOURS 8→12` | 12 neighbours/query | 982 s @4 workers / 2,749 s serial per 400 mol (an_time.md); Δ unmeasured |
| 33 | 33/46 | analog runner: comments only, no constant changed | MODE 'dump', LOOP_CAP_S 2700 s, END_HOURS 7.25 h | as above |
| 38+39+40 | 37/54 | e160 replaces overlay+AN2+ICE+GL: FC+AN2+6P fusion | _W_SPEC_FC .35 unused, _FC_SCALE 1.35, _LIB_GUARD .825, _FORCE_LOCK_R1 False, guard 8.75 h−300 s skip<240 s, ICE/GL min(1500,max(120,(left−360)·.45)) s, AN2 τ .80/2.0, AN2 floor −.5, AN2 share .5, V10 2 seeds, V11 .60/.40 | GPU 5 models ×400×≤25; ICE/GL ≤2×1500 s; elapsed_s logged |
| new | 41/59 | neural rank-1 swap: ICE-blind, 4/4 | C2_ARM 'a', C2_CAP 15/400, C2_LIB_GUARD .825, C2_START_MAX_H 8.80, C2_ABORT_H 8.90, z ddof 0 | cached scores: s |
| new | 42/61 | final checks (p531s proof JSON, p531m print → same score) | — | trivial; asserts `analog_cands.json` non-empty |

## 6-model weights (e160 c37 L809–815, audit `pos_lams`)

ICE+GL: ICE .25/GL .25/V10 .22/V9 .10/CP .10/V11 .08 · one: .34 ICE-or-GL/V10 .26/V9 .14/CP .14/V11 .12 · neither: V10 .48/V9 .22/CP .16/V11 .14. 2–25 only (KEEP1); mirrored `_C2_LAMS_6/5/A`.

## Flags

- e160 `except Exception` → `error:…`, rerun continues: fusion silently off → V66AG base (0.517), ≈−0.014.
- e160 skips if start >8.60 h (8.75 h−300−240 s); upstream guards run to 8.80 h → same 0.517.
- swap aborts (file unchanged) on >8.80 h, 8.90 h, missing `_C2_E160_STATE`, e160≠applied, no fire, exception → +0.004 vanishes.
- ICE/GL budget may fall to 120 s; no scores → those lists take the 4-model negative weights (the swap's own lists).
- dead knobs `_W_SPEC_FC .35` (w_spec=0), `_z_trinity` discarded, `is_virt=None` yet `n_virt_imputed` counts; missing `frozen_candidate_evidence.parquet` → library guard off; `analog_cands.json` missing → AN2 off.
- visible ids: cell 3 `IS_RERUN` from `TEST_SIGNATURE != 654e030e…`; commit = 12 molecules, ICE/GL 240 s, AN2 τ 2.0 ≠ rerun.

## Control (jitter, bench_npc 655, 300 draws, same λ grid, fit-selected)

base z(sc)+z(gl)+z(pop) MRR@25 .66238 (fit .658/test .667); jitter test +.00064 (fit +.00286); λ=.05 fixed test +.00336, 42.7 % draws ≥+.0039; jitter crosses rank 1 for 2.19 of 125 board molecules/draw, 36.3 % draws gain ≥+.004. Arms: e160 +.002, n12 +.001 below floor; swap +.004 matched by 36 % draws. **No arm beats the control.**

Idea: guard chain can drop 0.014 silently — raise e160's start budget past 8.80 h, print `status` + swap abort reason, price it on bench_npc (`r5_swapbench.md`).
