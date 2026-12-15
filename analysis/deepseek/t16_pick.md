wcap + wcu

# T16_PICK — the 12-14 final pair, priced by swap-set difference

Wrote only under `analysis/deepseek/`; `kaggle/` and `HANDOFF.md` untouched; nothing pushed, submitted or
posted. Bench: r5 clean 116 (hold keys), md5 halves, 2,000-draw same-rank controls, **both** r5 base orders
(`nnpop` = the `n1_leakfree`/`c13_b_parity` order, `san` = the order the t13_caps cap ledger was measured
on), because the arm-b eligible count is order-dependent (3 vs 24 lists) while every structural fact below
is not.

Board of record (BRIEF 19:00Z + 04:10Z): 11 kernels at **0.543** — wcap, wca, tnc, wcu, wc50n, wc50, wcn,
wc50w, wsk, wr3, + one 07:23 unnamed — guards 0.531, tnw/r2w 0.539. Private = 275 of the 400 lists,
final score = the better of the 2 picks.

## 1. What each 0.543 kernel changes, verified in the shipped cells (`work/t16_probe.json`)

Every one of the ten named kernels is `C2_ARM = 'a'` with `C2_CAP a=15` (wca/tnc: 25) and the arm-b
slices in **cell 41 line 273**. `wcn` is the only notebook with an extra cell (43: neon17 tails; 44 cells
vs wcap's 43 in the same parse — `work/t14_cells.txt` counts the same pair as 41 vs 40). So the whole
0.543 plateau is one base with one knob turned: either the arm-b slice numbers, the arm-a cap, the rank
set, or (wsk) one branch inside the compressed cell-37 blob.

| kernel | exact diff vs wcap | r5 fires (san / nnpop) | r5 swap set vs wcap | adds on unseen 400 lists |
|---|---|---|---|---|
| **wcap** | reference | 33 / 4 | — | — |
| wca | c41 L20 `C2_CAP a: 15→25` | 33 / 4 | **identical** (jac 1.000; arm-a eligible 9 san / 1 nnpop < 15, cap never binds) | arm-a ranks 16–25: **12–16** (arm-a eligible 27–31 of 400) |
| tnc | c35 pack + `v11tnp` dataset (V11-TNP re-fuses every list) | n/m | not measurable on r5 (no TNP scores) | every list's margins; **−0.33** [−0.77, −0.03] on the 220-bench r5 half, −0.23 over all 220 |
| **wcu** | c41 L273 `[:30]→[:400]` both strata | 33 / 4 | **identical** | b ranks **31+**: 7.9 nonweak + 26.7 weak = **34.6** (r5 rate) / **0** (v69) |
| wc50n | L273 nonweak `[:30]→[:50]` | 33 / 4 | identical | **7.9** / 0 |
| wc50 | L273 both `[:30]→[:50]` | 33 / 4 | identical | **27.9** / 0 |
| wcn | c43 neon17 tails only | 33 / 4 | identical (byte-identical rank-1 set by KEEP1) | **0** |
| wc50w | L273 weak `[:30]→[:50]` | 33 / 4 | identical | **20** / 0 |
| wsk | **cell 37, decompressed line 812** (verified by decoding both blobs): the no-ICE/GL `else:` branch of the 4-paradigm re-sort becomes `_new_preds.append(_sep.join(_cands)); _audit['n_neg_fused'] += 1; continue` | 33 / 4 | identical on the bench order; cell-37 probe: **8 extra fires / +0.024 units (san)**, 0 on nnpop, 0 challenger changes anywhere | re-decides, does not widen: ≤8 fire flips, fire count still capped 30/30 |
| wr3 | c41 L137 `same = [s for s in L[1:3] …]` (rank 2 **or 3**) | 39 / 8 | **6 changed + 6 added**; Δ vs wcap **0.000** units on san (the 6 extra fires add exactly nothing) / **−0.500** on nnpop | re-decides, does not widen: 6 rank-3 swaps inside the same capped slices |
| +1 (07:23) | **unattributable** — no notebook on disk matches it | — | — | — |

Two bench facts that keep this table honest:

- **The absolute price is order-dependent; every conclusion below uses differences only.** The same wcap
  fires price **+1.4762 units on `san`** (4 fix / 2 hurt, jitter p_ge 0.072) and **0.0000 on `nnpop`**
  (1 fix / 1 hurt, p_ge 0.400), i.e. the bench cannot even fix the base's own level. Because the eight
  cap variants have wcap's exact fire set, they inherit wcap's absolute price in each order, so their
  pairwise Δ is **0.000 in both orders, not a measurement artifact**. wr3 on `san` prices +1.4762 — the
  same as wcap, its 6 extra fires netting exactly zero — and −0.5000 on `nnpop`.
- **A fire count is not a breadth claim.** `sel` writes arm-a ≤15 plus b ≤30 nonweak plus b ≤30 weak, so
  on the hidden 400 the b caps already bind (estimated eligible 37.9 / 56.6 at the r5 rate). wr3 and wsk
  change *which* swaps are written inside those caps; only the cap knobs (wca's arm-a 25, wc50n/wc50/wc50w/
  wcu) change *how many* lists are reached.

Reading of the table:

1. **The r5 bench cannot separate eight of the ten kernels.** wcap, wca, wcu, wc50n, wc50, wcn, wc50w and
   wsk produce *the same 33 (san) / 4 (nnpop) fires with the same challengers*, in both orders. The caps
   do not bind on 116 lists (nonweak eligible 7, weak 17 ≤ 30) and the arm-a cap does not bind either
   (9 eligible < 15). Every cap-family "difference" is therefore **unseen-list-only by construction** —
   which is exactly what the hedge wants, and also why the r5 Δ vs wcap is 0.000 for all of them (their
   absolute r5 price is wcap's own, +1.4762 on san / 0.0000 on nnpop).
2. **Only wr3 changes the visible swap set**, and its Δ vs wcap is neutral-to-negative: 6 added + 6 changed
   fires, **Δ 0.000 units on `san`** (the added swaps add exactly zero, halves 0/0) and **Δ −0.500 units on
   `nnpop`** (1 hurt, 0 fix). One unit = 1/116 of the mean MRR = +0.0086 public ≈ +0.0036 private, so wr3's
   −0.5 is **one private flip against**.
3. **wsk is not a big swap-set change.** The bench order is already a post-fallback proxy, so the probe is
   one extra application of the shipped `rerank_multi`: it reorders 107–112 of 116 lists but changes only
   **8 fire decisions on `san` (0 on `nnpop`), 0 challengers, +0.024 units**. wsk's value is the *removal*
   of a measured-negative branch (−0.3164 units measured, p_ge 0.90 → skipping is +0.3164 on those lists,
   ≈ +0.0002…+0.0007 at 400), not a different swap set.
4. tnc is the only unmeasurable *swap* change (V11-TNP re-fuses everything) and its nearest price is
   negative on a 220-list bench. It is not a hedge, it is a different bet with a known-bad sign.

## 2. Slot-2 option value, and why the pair is wcap + wcu

`max(A,B) = A + (B−A)⁺` on the private total, so slot 2 is worth `E[(Δ)⁺]` with `Δ = slot2 − slot1`,
and it is free only where slot 1 does nothing. Nesting matters: for two cap variants the extra swaps are
**by construction lists the smaller kernel never touches** (same sorted eligible array, only the slice
end differs), so the pair score is slot 1 plus the extra band's positive part — never below slot 1.

| slot 2 (vs wcap) | nested? | r5 Δ | extra swaps at 400 (r5 rate / v69) | E[(Δ)⁺] | P(Δ>0) | P(pair>copy) |
|---|---|---|---|---|---|---|
| **wcu** | strict superset | 0.000 | **34.6 / 0** | **+0.0020** (avg over reach ≈ +0.0010) | 0.415 | **0.889** |
| wc50 | strict subset of wcu | 0.000 | 27.9 / 0 | +0.0018 | 0.405 | 0.887 |
| wc50w | strict subset of wcu | 0.000 | 20 / 0 | +0.0014 | 0.378 | 0.882 |
| wc50n | strict subset of wcu | 0.000 | 7.9 / 0 | +0.0008 | 0.292 | 0.872 |
| wca | disjoint arm (a, not b) | 0.000 | 12–16 / 12–16 (reach-certain) | +0.0009 | 0.314 | 0.875 |
| wsk | re-decision (cell 37) | 0.000 | 8 san / 0 nnpop (re-decides inside the caps) | +0.0002…+0.0007 (measured +) | ~0.5 | — |
| wr3 | re-decision (rank 3) | 0.000 / −0.500 | 6 (inside the caps) | **≤ 0** | 0.0–0.1 | — |
| wcn | identical | 0.000 | 0 | 0 | — | 0.857 (= wcap) |
| tnc | re-fusion | n/m | all | −0.33 (r5 half of the 220 bench; −0.23 over all) | — | — |

`E[(Δ)⁺]` / `P(pair>copy)` are t14 §3's model (same public delta, fires-weighted posterior); the extra-swap
counts are t13_caps' reach (r5 eligible rate 0.292 nonweak / 0.210 weak vs v69's 0.183 / 0.106 — under v69
the 400 eligibility is 23.8 / 28.6, i.e. **below 30, so no cap variant adds anything**).

Three facts decide it:

- **wcu dominates every other cap variant as slot 2.** wcap ⊂ wc50n ⊂ wc50 ⊂ wcu pointwise on the swap
  arrays (same sort, larger slice), so for every list `max(wcap,wcu) ≥ max(wcap,X)`. Same public score
  (0.543), strictly more of the disjoint band, and the max is floor-ed at wcap's own private score.
- **The two kernels that really disagree on r5 are the two that do not pay for it.** Literal "differ most"
  is wr3 (12 lists differ) and wsk (8), and their Δ vs wcap is **≤ 0** (wr3: 0.000 san / −0.500 nnpop) or
  **0.000 with a separate measured-positive fallback removal** (wsk). A hedge between two re-decisions is
  two bets on the same 400 lists; a hedge between nested caps is one bet plus a free option on lists slot
  1 leaves alone.
- **wca is the same trade with a smaller band and better reach certainty** (arm-a 27–31 of 400 is
  observed, the 31+ b band is a rate extrapolation). Averaged over the two reach scenarios the two
  options are a wash (+0.0010 vs +0.0009); wcu wins on the stated criterion (largest difference at
  0.543) and on σ (0.0054 vs 0.0026), wca wins if you refuse to buy the unmeasured 31–50 band. That is
  the one honest fork; the default is wcu.

**Slot 1 = wcap** for the reason t14 §1 established and nothing on the board has changed: at the same
+3 public flips it has the fewest fires (75 capacity vs 85/95/115), i.e. the most concentrated evidence,
P(priv>copy) 0.857 vs 0.843–0.832. **Pair P(priv>copy) = 0.889**, the highest of any pair in the table.

## 3. Rejected pairs

- **wcap + wca** (t14's default): dominated by wcap + wcu under the stated criterion — 12–16 extra swaps
  vs 34.6, option +0.0009 vs +0.0020. Keep wca only if the 31+ band is judged unpriceable *and* the
  arm-a band's reach certainty is worth more than the option size.
- **wc50n + wc50w** (the "two disjoint slices" hedge): both slices are strict subsets of wcu's band, and
  the pair throws away everything beyond 50. `max(wcap, wcu)` weakly dominates it.
- **wcap + wcn**: wcn's rank-1 set is byte-identical to wcap's (KEEP1 asserts, neon tails only) — a
  wasted slot, maximum difference zero.
- **wcap + wr3**: the only pair that visibly disagrees on r5, and the disagreement is Δ = 0.000 (san) /
  Δ = −0.500 (nnpop) units. Not a hedge, a coin flip with a non-positive r5 mean.
- **wcap + wsk**: wsk's r5 swap set is identical to wcap's; its whole difference is 8 re-decided fires on
  `san` (0 on `nnpop`) inside the same caps plus the fallback removal (+0.0002…+0.0007), which is real but
  3–5× smaller than wcu's band. Third choice.
- **wcap + tnc**: TNP re-fuses every list (not a disjoint increment) and its nearest price is −0.33
  [−0.77, −0.03] on the 220-bench r5 half (−0.23 over all 220). Out on r5 sign, exactly as t14 R3 said.
- **the 07:23 unnamed 0.543**: unattributable — no notebook, no audit, no swap set. It cannot be priced,
  cannot be re-run, and pairing it would violate R4 (never a slot you cannot see as a scored kernel).

## 4. RULE R547 — if one of the running tests scores 0.547+

Running: **wr3i, wski, wc50gi, wgi3 (inverse guards), hlib, hnf** (b caps 400). A 0.547 = +1 public flip
= +0.00182 private, and the marginal lookup gives P(priv>copy) 0.876–0.958 at that score versus 0.857 for
any 0.543. So the 0.547+ kernel takes slot 1 outright; the rule only decides slot 2.

**R547.0 — chains.** Write the nesting first and never pick two members of one chain:

- Chain C (b-band: same sort and same eligibility, only the slice end — or, for `hlib`/`hnf`, a relaxed
  gate that removes nothing — differs): `wcap = wcn ⊂ wc50n, wc50w ⊂ wc50 ⊂ wcu ⊂ hlib, hnf`.
  (`hlib` drops the 0.825 lib guard, `hnf` drops the `fused > 0` gate; both keep caps 400, so both are
  supersets of wcu, never disjoint from it.)
- Chain A (arm-a cap on the same base): `wcap ⊂ wca` (arm a 15→25).
- Re-deciders (not nested — they change *which* swap is written, not how many): `wsk`, `wr3`, `wr3i`, `wski`,
  `wgi3`, `wc50gi` (the guards act inside the top-30 slices, so they never touch the 31+ band), and `tnc`
  (V11-TNP re-fuses every list).

**R547.1 — slot 1** = the highest-scoring kernel; tie → the fewest fires. (A 0.547+ beats every tie-break.)

**R547.2 — slot 2** = the largest `E[(Δ vs slot 1)⁺]` whose swap set is *not* nested in slot 1's:

1. slot 1 is a cap-banded b kernel:
   - `wcap`, `wc50n`, `wc50w` (nothing beyond 30 in either stratum): **slot 2 = wcu** (the largest b band,
     estimated 34.6 extra lists).
   - `wc50` (has 31–50; residual band 51+ ≈ 6.6 lists at the r5 rate): **slot 2 = wca** (12–16 arm-a lists
     beats that residual), or `wcu` only if you want the 51+ lists instead.
   - `wcu`, `hlib`, `hnf` (whole b band): **slot 2 = wca** — the arm-a band is the only 0.543 increment
     outside every b-band.
2. slot 1 is an arm-a variant (`wca`, `tnc`) → **slot 2 = wcu**.
3. slot 1 is a re-decider (`wr3*`, `wsk*`, `wgi3`, `wc50gi`) → **slot 2 = wcu** (the 31+ band is disjoint
   from every top-30 re-decision).

**R547.3 — hard stops, unchanged from t14 R4.** Never the plain 0.531 copy; never two byte-equivalent
kernels (wcn with wcap); never a 0.531 guard; never the unnamed 07:23 slot; both picks must be visible as
scored kernels in the final-pick UI before the deadline.

Two 0.547+ scores: pair them, one from each chain (never two cap variants, never a nested pair); if they
are both cap-banded, pair the wider one with wca.

## 5. Files

- `work/t16_sets.py` → `work/t16_sets.json` — the shipped cell-41 arm-a/arm-b selection replayed on r5 in
  both orders, per-kernel fire sets, prices, pairwise overlap and the list-level bootstrap of `(Δ)⁺`.
- `work/t16_wsk.py` → `work/t16_wsk.json` — the cell-37 fallback probe (8 fire changes, 0 challenger
  changes, +0.024 units) that bounds wsk's swap-set difference.
- `work/t16_probe.py` → `work/t16_probe.json` — the cell/line diff of all ten notebooks (C2_ARM, C2_CAP,
  the `sel` slices, `same`, the neon cell).
- `work/t16_nbdiff.py` + `work/t16_blobdiff.py` — cell 37 is a compressed blob in the notebook, so the
  wsk diff is taken on the **decompressed** source (861 lines each; the single changed line is 812) rather
  than on the encoded string.
- `work/t16_prices.py`, `work/t16_dump.py` — the printed price/overlap tables (absolute per order and
  Δ vs wcap) quoted in §1–§2.
- Evidence reused (not rewritten): `work/t13_caps.json` (reach rates), `work/t14_final_price.txt` /
  t14 §3 (`E[(Δ)⁺]`, `P(pair>copy)`), `work/t14w_fallback.json` (fallback order price),
  `research/r1213/ft/eval_tnp1.json` (TNP −0.33), `work/c13_b_parity.json` (the parity harness pattern).
