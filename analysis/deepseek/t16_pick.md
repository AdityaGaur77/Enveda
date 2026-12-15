wcu + wca

# T16_PICK — the 12-14 pair: **wcu + wca** (supersedes the 12-13 13:03 draft, which said wcap + wcu)

**One line:** `wca` and `wcu` each contain **wcap's entire swap set** (arm-a cap 15→25; b slices 30→400),
so on every hidden list at least one of the two picks replays wcap's exact rank-1 decision and the other
can only *add* an option — the pair is wcap-safe by construction and is the widest **disjoint** swap-set
difference available at 0.543 (≈47–51 of 400 lists vs 34.6 for wcap + wcu).

Wrote only under `analysis/deepseek/` and `work/t16_*`; `kaggle/` and `HANDOFF.md` untouched; nothing
pushed, submitted or posted. Cell facts below were **re-verified today straight from the 20 notebooks on
disk** (`analysis/deepseek/t16_pick_cells*.py` → `work/t16_pick_cells{,2,3}.txt`). Bench numbers are the
ones measured on 12-13 in the t13/t14/t16 runs; **the bench itself cannot be re-run here** — `work/c13_b_parity.py`,
the r5 clean parquet and `hold_keys.txt` are all absent from this checkout — so every bench figure is quoted
with its provenance and never presented as a fresh run.

## 0. Board of record

11 kernels at **0.543**: wcap, wca, tnc, wcu, wc50n, wc50, wcn, wc50w, wsk, wr3, + one 07:23 unnamed.
Guards (wcg, wcg15, wcg3, wc50g, wc50ng, wgsk, wr3g) **0.531**; tnw / r2w **0.539**.
Private = 275 of the 400 lists; public ≈ 125. One rank-1↔2 flip = 0.5 MRR = **+0.004 public = +0.00182
private**; 1 r5 unit = 1/116 mean MRR = +0.0086 public ≈ +0.0036 private.

Eleven identical public scores is zero information about the ordering — every structural statement below
is a statement about *which lists get a swap*, not about a 0.004 board step. The pick is decided by
set algebra on the shipped code plus reach, never by the tie.

## 1. What each 0.543 swap set adds vs wcap (cell 41 / cell 37, verified)

All ten named notebooks are the same base (`C2_ARM='a'`, `C2_LIB_GUARD=0.825`, arm b challenger = the
list's rank 2, `fused>0` gate at c41 L164) and the whole 0.543 plateau is **one knob in one cell**:

```
c41 L20   C2_CAP = {'a': 15, 'b': 15, 'c': 25}...
c41 L137  same = ([L[1]] if L[1] not in _C2_BAD else []) if arm == 'b' else [...same-formula...]
c41 L164  if arm == 'b' and not fused > 0:  continue
c41 L273  sel = fires[C2_ARM] + [b nonweak ...][:30] + [b weak ...][:30]      <- the write set
```

| kernel | verified edit vs wcap (cell / line) | relation of the swap set | adds on the unseen 400 (r5 rate / v69) | r5 bench Δ vs wcap |
|---|---|---|---|---|
| **wcap** | — reference (43 cells) | ref | — | +1.4762 u (san) / 0.0000 (nnpop); 33 / 4 fires |
| **wcn** | 44 cells: c41 **byte-identical**, extra c43 = neon17 tails | **identical rank-1 set** (KEEP1 asserts, fail-closed) | **0** | 0 |
| **wcu** | c41 L273 b slices `[:30]→[:400]` **both strata** | **strict superset of wcap** | b 31+: 7.9 nonweak + 26.7 weak = **34.6 / 0** | 0.000 (same 33 / 4 fires) |
| wc50 | L273 both `[:30]→[:50]` | subset of wcu | 7.9 + min(56.7,50)−30 = 27.9 / 0 | 0.000 |
| wc50n | L273 nonweak `[:30]→[:50]` | subset of wcu | 7.9 / 0 | 0.000 |
| wc50w | L273 weak `[:30]→[:50]` | subset of wcu | 20 / 0 | 0.000 |
| **wca** | c41 L20 `'a': 15→25` | **superset of wcap in arm a only** | arm-a 16–25: **12–16 / 12–16** (observed 27–31 eligible of 400) | 0.000 (arm-a eligible 9 san / 1 nnpop < 15: cap never binds) |
| tnc | c37 V11-TNP pack + c41 a-cap 25 | re-fuses **every** list, not a disjoint band | re-decides all 400 | −0.33 [−0.77, −0.03] on the 220-bench r5 half (−0.23 over all 220) |
| wr3 | L137 `[L[1]]→L[1:3]` (rank 2 **or** 3) | re-decision *inside* the 30/30 slices | 6 changed + 6 added per 116 → ≤41 of 400, confined to lists wcap already fires on | 0.000 u (san: the 6 extra fires add exactly nothing) / **−0.500** (nnpop) |
| wsk | c37 **decompressed L815**: the no-ICE/GL 4-paradigm fallback re-sort is replaced by `append(cands); continue` | re-decision through the no-ICE/GL branch; fire set identical on the bench | 8 fire re-decisions / 116 (0 on nnpop), 0 challenger changes | +0.024 u (san) / 0; the removed branch itself is +0.3164 u on its lists → +0.0002…+0.0007 at 400 |
| +1 (07:23) | **no notebook on disk matches it** | unattributable | — | — |

Two facts that keep the table honest:

1. **A fire count is not breadth.** Only the cap knobs change *how many* lists are reached; wsk / wr3 change
   *which* swap is written inside the same capped slices, and tnc changes every margin. On the hidden 400 the
   b caps already bind (r5-rate eligible 37.9 nonweak / 56.6 weak vs caps 30/30), so wcap leaves 34.6
   b-lists unwritten and 12–16 arm-a lists unwritten.
2. **The r5 bench cannot see the cap knobs at all** (covered-region eligible 7 of 24 non-weak lists, 17 of 81
   weak, arm-a 9 — all under the caps), so every cap-family "difference" is unseen-list-only *by construction*.
   That is exactly what a hedge wants, and it also means no bench number may be used to rank them. Scaling
   those rates to the working 130/270 split gives 37.9 / 56.7 eligible of 400 (r5 branch) versus 23.8 / 28.6
   (v69 branch, t13_caps §24–29) — so under the conservative branch the b band is **empty**; the arm-a band is
   observed, not extrapolated, and does not shrink.

## 2. Why wcap must not take a slot (the correction to the 13:03 draft)

Pointwise, on every hidden list:

- `wcu(i) = wcap(i)` wherever wcap fires (same sorted `fires`, only the slice end differs, 30 ⊂ 400);
  on the 34.6 b-lists wcap leaves alone, wcu swaps (better **or** worse).
- `wca(i) = wcap(i)` on every b-list, and additionally swaps on the 12–16 arm-a lists wcap leaves alone.
- arm a (no ICE/GL) and arm b (ICE/GL present) are **disjoint by the arm test** (c41 L125), so wca's band
  and wcu's band never touch the same list.

The code makes those three claims mechanical, not interpretive:

```
c41 L259  fires[arm] = (e if arm == 'b' else e[:C2_CAP])   # arm b is NOT capped; C2_CAP only binds C2_ARM
c41 L267  sets = {a: {e['mid'] for e in fires[a]}}          # a ∩ b = {} (L125), so the exclusion is vacuous
c41 L273  sel = fires['a'] + b_nonweak[:N] + b_weak[:N]     # N = 30 (wcap) or 400 (wcu)
c41 L279  for e in sel: picks[e['mid']] = (e['lead'], e['chal'])
```

`C2_CAP['b'] = 15` is therefore **dead code** under `C2_ARM='a'`: the b arm is sliced only at L273, and the
30-entry prefix of a marginally-sorted list is identical whether the slice end is 30 or 400. `picks` is
keyed by `mid` with no global count limit, so the write set is exactly the union of the three slices —
`sel(wcu) ⊇ sel(wcap)` and `sel(wca) ⊇ sel(wcap)` with equality on the opposite arm's stratum.

Therefore, per list,

```
max(MRR_wcu, MRR_wca) >= MRR_wcap        (on a wcap list one pick replays wcap exactly;
                                          on a b-extra list wca replays wcap exactly;
                                          on an arm-a-extra list wcu replays wcap exactly)
```

and summing over the 275 private lists, `score(wcu, wca) >= score(wcap, X)` for **every** X. So a slot spent
on wcap is a slot spent on a kernel that both remaining picks already reproduce — the 13:03 draft's
`wcap + wcu` dominated by the same argument, its b-band option (+0.0018) retained for free and its arm-a
band (12–16 lists) thrown away. `P(pair > copy)` gets wcap's 0.857 as a **floor**, not as a target: the
event `{max > copy}` contains `{wcap > copy}`.

The counter-argument the draft used — same +3 net public flips at fewer fires (wcap capacity 75 = 15+30+30,
wca 85, wc50n 95, wc50 115, wcu uncapped in b), so wcap is the better *single* — holds for a single
submission and is irrelevant here: it prices wcu's extra band as risk, while in a max-of-two that band's
downside is fully covered by wca (and wca's downside by wcu). Concentration earns nothing inside a max.

## 3. Pair table

Difference = lists of 400 on which the two picks write a different rank 1. Option = `E[(Δ)⁺]` from t14 §3's
model (same public delta, fires-weighted posterior), used only to order pairs that are not dominance-related.

| pair | difference (r5 rate / v69) | floor | option vs the pair's better member | verdict |
|---|---|---|---|---|
| **wcu + wca** | 34.6 + 12–16 = **46.6–50.6 / 12–16** | **wcap, pointwise** | b band +0.0020 at r5 reach, **+0.0009 averaged** over reach (t14 §3); arm-a +0.0009; total **≈ +0.0018 averaged / +0.0029 at r5 reach** | **PICK** |
| wcap + wcu | 34.6 / 0 | wcap | b band only: +0.0020 r5 reach / +0.0009 avg | dominated by the pick; gives up the arm-a band for nothing |
| wcap + wca | 12–16 / 12–16 | wcap | arm-a only: +0.0009 | dominated by the pick (gives up 34.6 b-lists) |
| wcu + wsk | 34.6 + 8/116 re-decisions | wcap | +0.0002…+0.0007 | runner-up: real, measured-positive, but 3–5× smaller and not a band |
| wcu + wr3 | 34.6 + ≤41 / ≤0 | wcap | ≤ +0.0005 | widest *raw* count, worst geometry: the 12/116 differences are re-decisions on lists **wcu already fires** (option = "which swap", not "swap vs no swap"), and the bench sign is 0.000 / −0.500 |
| wc50n + wc50w | 7.9 + 20 (both inside wcu) | wcap | < wcu's band | "two disjoint slices" is a strict subset of one kernel |
| wcu + wcn50 | 34.6 + 0 (wcn50 ≡ wc50 + tails) | wcap | = wcu alone | wasted slot |
| wcap + px | ≤15 demotions, **r5 reach 0** | — | unpriced | only if its audit shows `eligible > 0` *and* it holds 0.543 |
| any + tnc | every list re-fused | — | negative | out on r5 sign, as t14 R3 |

Reading: **wcu + wca maximises the difference that is also free.** The pair differs on 47–51 of the 400
(32–35 of the 275 private) and on none of those lists can it score below wcap. The only pair with a larger
raw difference is wcu + wr3, and wr3's differences are re-decisions *inside* wcu's own fire set with a
zero-to-negative measured sign — decorrelation on lists both picks already touch is not a hedge, it is a
coin flip on the same list.

Two footnotes on the option column, because they are the weakest part of this pick:

- The b-band +0.0020 is the **r5-reach** branch of t14 §3. t14's own averaging over its two reach scenarios
  (`v69` says the band is empty) halves it to ≈ +0.0009 — the same as wca's arm-a band. The pair's honest
  averaged option is therefore **≈ +0.0018 private**, not +0.0029.
- The nearest *measured* relative of the 31+ band is negative: the weak 15→30 increment cost −0.50 units on
  r5 (one break at eligible position 16), and the non-weak 15→30 band had zero reach (t13_caps §20). That is
  exactly why this band must not be the *reason* for the pick: in a max-of-two its downside is covered list
  by list by `wca`, so it enters as free variance, not as expected gain.

Order in the UI: either; the score is the max. Put **wcu first** only because it is the wider floor
(34.6 lists) and the more likely single.

## 4. R547 — the rule if one of the running tests scores 0.547+

Running: **wr3i, wski, wc50gi, wgi3** (inverse guards) and **hlib, hnf** (b caps 400). Verified edits:
`wgi3`/`wgi15` = keep a swap only when `rc[0] < 3.0 / 1.5 · rl[0]` (**strict subset** of wcap's set);
`wr3i` = rank 2-or-3 **plus** inverse guard 1.5; `wski` = cell-37 fallback skip **plus** inverse guard 1.5;
`wc50gi` = inverse guard 1.5 + nonweak b cap 50; `hlib` = arm b ignores the 0.825 lib guard, caps 400;
`hnf` = `fused>0` gate removed, caps 400. The b-band chain is `wcap = wcn ⊂ wc50n, wc50w ⊂ wc50 ⊂ wcu`,
and **both `hlib` and `hnf` contain `wcu`** — but they are *incomparable with each other* (hlib adds the
lib-guarded lists, hnf adds the `fused≤0` lists; neither removes the other's stratum).

A 0.547 = **+1 public flip = +0.00182 private**, and the marginal lookup puts any 0.547+ at
P(priv>copy) 0.876–0.958 versus 0.857 for any 0.543. So a 0.547+ kernel is slot 1 outright. The rule only
decides slot 2, and it is the same set algebra as §2:

**R547.1** slot 1 = the highest score; at equal top score prefer the kernel that *contains* the others
(superset first), because as slot 1 it can only help the max.

**R547.2** slot 2 = the widest swap surface **not already in slot 1's set**, preferring reach-certain over
extrapolated:

1. slot 1 = `hlib` or `hnf` (caps 400, so it already contains all of wcu/wc50*) → **slot 2 = wca**
   (arm-a 16–25, the only 0.543 increment outside every b-band).
2. slot 1 = `wc50gi` (nonweak 31–50 only, and guard-subtracted) → **slot 2 = wca** (disjoint, certain);
   take `wcu` instead only if you want the guard's *removed* swaps covered — but the 0.547 would be evidence
   that removing them was right, so `wca`.
3. slot 1 = a guard/subset or re-decider (`wgi3`, `wgi15`, `wr3i`, `wski`) → **slot 2 = wcu**: it restores
   every swap the guard dropped and every 31+ list, so the pair bets both signs on the same lists, with
   wcu as the floor.
4. slot 1 = `wca`-like (arm-a) → slot 2 = `wcu`.
5. Two 0.547+ scores → pair them only if one carries the b band and the other the arm-a band or an
   out-of-band re-decision; never two members of one chain (`hlib`+`hnf`, `wcu`+`wc50*`); if both are
   cap-banded, pair the wider with `wca`.

**R547.3 — hard stops (unchanged from t14 R4).** Never the plain 0.531 copy; never two byte-identical
kernels (wcap / wcn); never a 0.531 guard; never the unattributable 07:23 slot; both picks must be visible
as scored kernels in the final-pick UI before the deadline (this is what excluded tnw/tnc on 12-12).

## 5. Rejected defaults

- **Pick the two highest public scores / earliest submits.** Eleven-way tie; the board has no resolution
  left inside its own same-size jitter band (45 fires: p95 +0.024, best-of-400 +0.040).
- **wcap anywhere.** §2: wcap's every decision is replayed by both wcu and wca; in a max-of-two it buys
  exactly zero and costs the arm-a band.
- **The paired "two disjoint slices" hedge (wc50n + wc50w).** Both slices sit inside wcu's band; the pair
  throws away the weak 31–50 tail and the nonweak 31–50 tail differently but never exceeds `wcu`.
- **wcn / wcn50 as insurance.** Rank-1 set byte-identical to wcap / wc50 (KEEP1 asserts, tails only) —
  pair floor never rises, and a neon failure makes the slot exactly 0.
- **tnc.** Not a hedge: V11-TNP re-fuses all 400 margins (nothing disjoint) and the nearest price is
  −0.33 [−0.77, −0.03]; the board's own tnc tie cannot rescue a known-negative sign.
- **px.** Board-only (r5 reach 0: no example molecule ever at rank 1 of the clean 116). Up to 15 out-of-band
  demotions, unpriced; admissible as slot 2 only if its log shows `eligible > 0` and it did not lose.
- **the 07:23 unnamed 0.543.** No notebook on disk matches it — cannot be priced, re-run or attributed;
  pairing it would violate R4.

## 6. Risks, stated plainly

- The b band (31+) is a **lower-margin** band (fires are sorted by fused margin descending), its nearest
  leak-free price is *negative* (weak 15→30 = −0.50 units), and under v69's reach it is empty. The pair does
  not need it to be positive: its downside is covered list-by-list by wca, so it enters the max as free
  variance. If the band is as bad as its nearest relative suggests, the pair simply collapses to wcap's
  score and loses nothing.
- The arm-a band's nearest measured price is 0/1 (nine arm-a fires, one hurt) — i.e. ≈neutral, not proven
  positive; its value here is the *option* on 12–16 never-swapped lists, not a positive mean.
- 0.543 is a plateau, not a measurement: if the private split disagrees with the public on the trio's 3 net
  flips, all eleven kernels move together and no pairing rule can help. That is a property of the bet, not
  of the pick.

## 7. Files and provenance

- `analysis/deepseek/t16_pick_cells.py` and `…/t16_pick_cells2.py` → `work/t16_pick_cells.txt`,
  `work/t16_pick_cells2.txt` (repo-root `work/`) — cell-41 source of all 20 notebooks, 43/44-cell census,
  the line-by-line diff vs wcap (L20 cap, L259 arm cap, L267 sets, L273 `sel`, L279 write), the whole-notebook
  change map (only c41 for the cap/guard kernels, c37 for tnc/wsk, +c43 for wcn/wcn50), the **decoded**
  cell-37 diff (wcap vs wsk, the single changed line), and the cell count that proves wcn's rank-1 set
  identical.
- `work/t16_pick_cells3.py` → `work/t16_pick_cells3.txt` — the running/guard candidates (wgi3, wgi15,
  wc50gi, wr3i, wski, hlib, hnf, wc50ng, wcg3) so R547 is written against the code that is actually queued.
- `work/t16_c41_dump.py` → `work/t16_c41.txt` — full arm-a/b logic of wcap's cell 41 (arm test L125,
  challenger set L137, gates L157–165, `sel` L273), the source of the dominance argument in §2.
- Reused, not re-measured — the 12-13 run outputs are **not in this checkout** (repo-root `work/` holds only
  these t16 files, `analysis/deepseek/work/` only three t15 scripts): `t13_caps.py` (reach 0.292/0.210 vs
  v69 0.183/0.106, 2,000-draw controls), `t14_final_price.py` (the `E[(Δ)⁺]` / `P(pair>copy)` model),
  the t16 bench fire sets (wr3/wsk prices), and `research/r1213/ft/eval_v11tnp.py` (the −0.33 TNP number).
- Compliance: wrote only under `analysis/deepseek/` and `work/t16_*`; `kaggle/` and `HANDOFF.md`
  untouched; no push, no submit, nothing posted or downloaded. No new arm is proposed here — this is a
  pick over kernels the board has already scored.
