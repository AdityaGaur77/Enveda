wr3i > hnf > hlib > wc50gi > wski   (out: wgi3, wgi15)

# T16_SLOTS — 7 candidates for the 5 last board slots

Wrote only under `analysis/deepseek/` + `work/t16_*`; `kaggle/` and `HANDOFF.md` untouched; nothing
pushed or submitted. Bench = r5 clean 116 (hold keys, md5 halves), **each candidate's real cell 41**
exec'd from its notebook and run through the `c13_b_parity` harness, 2,000-draw same-rank random-swap
controls. Order = `nnpop` (the `c13_b_parity` order; headline). `san` is run as a second order because
the arm-b eligible count is order-dependent (3 vs 24 lists).

Harness note (one deviation, forced): cell 41 routes arm b on "ICE/GL scored this list", which r5 does
not have, so `[M+H]+` presence stands in (as in `n1_leakfree`) and `_C2_LAMS_5` is patched to
`(0, .48, .22, .16, .14)` so `fused` is exactly the 4-neural margin. Everything else is the shipped
code, including each notebook's own `sel` line (line 273) exec'd verbatim.

## Headline

Nothing beats wcap on r5: **six of the seven are byte-identical to wcap's delivered swap set** on the
nnpop order (ΔMRR 0.00000), and only `wr3i` changes it (+3 arm-b rank-3 swaps, 0 lost, 1 challenger
changed, all neutral). So the 5 slots are decided by *new-swap surface on the hidden 400* + the board
fact — not by the bench, which cannot separate them.

| cand | cell-41 edit | arm-b swaps nn/san | new/chg/lost nn (san) | b-overlap wcap (nn) | Δrank-1 W−L nn (san) | ΔMRR nn (san) | jitter p_ge nn / new-swaps | rc[0]<1.5·rl[0] nn (san) |
|---|---|---|---|---|---|---|---|---|
| wcap | — | 3 / 24 | — | 1.00 | 0 (0) | 0 (0) | 0.400 / — | 3/3 (6/24) |
| **wr3i** | arm-b rank 2 **or 3** + guard 1.5 | **6 / 10** | **+3 / 0 / 0** (+3/2/17) | **0.50** | 0 (−4) | 0 (−0.01724) | 0.177 / **0.372** | 6/6 (10/10) |
| **hnf** | no `fused>0` gate, b caps 400 | 3 / 24 | 0 / 0 / 0 (0) | 1.00 | 0 (0) | 0 (0) | 0.381 / — | 3/3 (6/24) |
| **hlib** | arm b ignores lib guard 0.825, caps 400 | 3 / 24 | 0 / 0 / 0 (0) | 1.00 | 0 (0) | 0 (0) | 0.394 / — | 3/3 (6/24) |
| **wc50gi** | guard 1.5 + nonweak b cap 50 | 3 / 6 | 0 / 0 / 0 (0) | 1.00 | 0 (−4) | 0 (−0.01724) | 0.362 / — | 3/3 (6/6) |
| **wski** | guard 1.5 (+ cell-37 skip) | 3 / 6 | 0 / 0 / 0 (0) | 1.00 | 0 (−4) | 0 (−0.01724) | 0.379 / — | 3/3 (6/6) |
| wgi3 | guard 3.0 | 3 / 11 | 0 / 0 / 0 (0) | 1.00 | 0 (−4) | 0 (−0.01724) | 0.391 / — | 3/3 (6/11) |
| wgi15 | guard 1.5 | 3 / 6 | 0 / 0 / 0 (0) | 1.00 | 0 (−4) | 0 (−0.01724) | 0.396 / — | 3/3 (6/6) |

wcap baseline: 4 fires nnpop (1 arm-a + 3 arm-b), +0.0000 units (1 win, 1 loss); 33 san (9 a + 24 b),
+1.4762 units (4 wins, 2 losses). One unit = 1/116 MRR = +0.0086 public.

## Why this order

1. **wr3i — the only candidate with new swaps the bench can see.** Rank 2 *or* 3 means it fires on lists
   where wcap's rank-2 candidate fails the gate: +3 swaps, 0 lost, all three `rc[0]/rl[0]` ≤ 1.29 (the
   board's winner signature). Net 0 on r5 (the 3 are neutral), and the 2k-swap control gives its new set
   p95 +0.667, p_ge 0.372 — indistinguishable from 3 random rank-3 swaps, but it is a *superset* of
   wcap's arm-b set on the shipped-like order, so it can only add lists.
2. **hnf — largest hidden new-swap surface.** Caps 400 (+34.6 b lists at the r5 rate: 7.9 nonweak + 26.7
   weak) plus the removed `fused>0` gate, which on the hidden set frees exactly the ICE/GL lists where
   the 4 neural models agree and ICE/GL outvote them. r5-identical to wcap **by construction**: 4/4 raw
   agreement ⇒ every neural z-gap > 0 ⇒ `fused>0` automatically (measured: 0 of 3 and 0 of 24 arm-b
   agreements have `fused≤0`), so the r5 bench can neither support nor refute it. Highest variance.
3. **hlib — same 34.6-list cap band, plus the lib-guard stratum** (`library_max ≥ 0.825`, which arm b now
   ignores). Same nominal surface as hnf but the worst prior per new swap: those are the library-matched
   leaders the shipped guard deliberately protects. Zero bench signature (r5 has no
   `frozen_candidate_evidence`, so the guard score is empty and never binds).
4. **wc50gi — the only guard variant that is not purely subtractive**: guard 1.5 is a **no-op on the
   shipped-like order** (3/3 fires pass) and cap 50 adds the nonweak 31–50 band (7.9 lists at the r5
   rate, 0 at the v69 rate).
5. **wski — the insurance ticket.** wcap's exact swap set on nnpop + the cell-37 4-paradigm fallback
   removal, the only *measured positive* change in the set (+0.0002…+0.0007 at 400, from t14w's
   −0.3164 on the branch it skips). Zero new swaps, so it is a floor-raiser, not an upside bet.
6. **wgi3 — pure guard 3.0**, strictly subtractive, 0 new swaps; keeps 11/24 san b fires vs 6 for 1.5,
   so it is the least damaging of the two pure guards, but it can only lose swaps.
7. **wgi15 — pure guard 1.5**, strictly subtractive and *dominated*: wski is the same cell-41 edit plus
   the fallback removal, and wc50gi is the same guard plus the 31–50 band.

## The board fact (rc[0] < 1.5·rl[0]) on r5

- nnpop (shipped-like order): **3/3** arm-b fires pass, and the one arm-b win has ratio 1.13 — the guard
  keeps every winner and loses nothing. Consistent with the board.
- san: only 6/24 pass, and all four r5-san wins have ratio 3.9–7.6 while the sole loss has 1.22. That is
  the ratio axis **inverted** vs the board, i.e. an artefact of ranking by `san`, so the guard's
  −0.0172 MRR there is *not* evidence against the guard (and its absolute price is below the random
  control, p_ge 0.95, on the same order).
- Consequence: the guard families are *subset* tickets. They preserve wcap's 3 public winners and can
  only remove swaps, so their value is variance reduction, never new upside.

## Caveats

- **Bench power is the binding limit.** nnpop has 3 arm-b fires; wcap's own swap set sits at jitter
  p_ge 0.40. No r5 number here can rank 7 candidates at ±0.000.
- hnf/hlib are *identical* to wcap on 116 lists (caps < 30 never bind; the gate is redundant without
  ICE/GL; no library evidence file), so their entire case is extrapolated reach from t16_pick §2.
- Nesting: hnf ⊃ hlib ⊃ wcu on the b-band. If `wcu` is already in the five, hnf+hlib are two versions
  of one ticket — then drop **hlib** (worst stratum) and give the slot to **wgi3**, the least
  subtractive pure guard.

## Files

- `work/t16_slots.py` → `work/t16_slots.json` — the 8 mechanisms × 2 orders: fires, per-list moves,
  prices, Δ vs wcap, b-only overlap and the new-swap jitter control.
- `work/t16_slots_mech.py` — proof that the `fused>0` gate never binds on r5 (0/3 nnpop, 0/24 san).
- `work/t16_slots_dump.py` / `t16_slots_verify.py` — cell-41 line diff and live source check per notebook.
- `work/t16_slots_table.py` — the printed table above.
