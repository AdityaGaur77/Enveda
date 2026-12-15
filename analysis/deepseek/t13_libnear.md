NO-GO

# T13_LIBNEAR — the near-miss band holds no truth, and on the board it holds no lists

Task: on "library near-miss" lists (`library_max` 0.6–0.825) the library top hit should take rank 1 more
often. Base `kaggle/p531wcap` = 0.543. Prices are r5 clean only (116 lists = `research/r1213/ft/hold_keys.txt`
∩ `work/r5_clean150.parquet`, md5 50/50 halves, 2000-draw jitter control, `n1_leakfree.py` framework).

**NO-GO.** The band has **zero** upside on the bench it was priced on (ceiling = 0.000 MRR units, not
"small"), and on the 400-molecule production bench it has **zero** population. Both directions of the
answer are the same: there is no near-miss list to act on.

---

## Defaults rejected

The three moves anyone would try first, and what kills each one here:

1. **"Lower the library threshold so near-misses promote too"** (`EXTLIB_TAU` 0.80 → ~0.60, or
   `EXTLIB_LIB_TAU` 0.90 → 0.825). The obvious edit, and already board-tested: probe **a1**
   (`analog → rank 1`, 10 lists) = **0.519, −0.012** (`t12_tie.md:56`). I did not stop there — §2
   shows the sign is forced for *every* threshold, and §1 shows there is no production population for
   a threshold to act on.
2. **"Add a quality bar so only confident near-misses promote"** (`EXTLIB_K=4`, or the 0.7–0.825 half).
   Measured: the highest-quality near-miss in the whole bench is `ZKMZBAABQFUXFE` — **72 matched
   peaks**, cosine 0.785 — and its truth is **absent from the list**, so the arm gains exactly 0.000
   there. A ≥4-peak floor leaves the production fire count at 2 lists (both already above it) and the
   loose count at 4, and the price is 0.000 either way.
3. **"Blend the library cosine into the rank-1 score"** — the neural rank-1/rank-2 swap family is
   board-exhausted (`BRIEF_1212`: every tweak ties at 0.539), so a new rank-1 scoring term is the same
   lever. Rejected on the brief, not on taste.

What I did instead: rebuilt the statistic twice, from the shipped library, with the notebook's own
spectrum preparation ([M+H]+/[M-H]- → 0.01 Da bins → per-bin max → top 120 → sqrt → **L2**, exactly as
`_nnet_lib_finish` / `build_spectra` do) and the notebook's `modified_cosine`:

- **production definition** = best cosine over library structures **that are candidates of the ±10 ppm
  pool window** — `library_max()` in `kaggle/manual/casmi26-v55-xform15-ONE-CELL.py:699-727`;
- **loose definition** = best cosine over *any* library structure in the window — what
  `kaggle/p531wcap` cell 33's `ac.direct_match(lib, q)` actually scores.

The L2 step matters and is where a first pass goes wrong: `work/r5_spectra.parquet` holds raw
normalised intensities (max 1.0, Σq² ≈ 1.2–2.8), not the prepared form. Comparing those against the
library amps inflates every cosine by ‖q‖ ≈ 1.1–1.7, so the same 0.6–0.825 window selects a *lower*
true-cosine slice and fires on 13 of 116 lists instead of 4. With the correct preparation no value
exceeds 1.0 (0/116).

---

## 1. The band does not exist on the board

`library_max` is **not a graded similarity**. Reproducible in one command
(`t13_semantics.py`, `t13_evrows.py`) on `p524_kaggle_out/frozen_candidate_evidence.parquet`, the
column cells 37/38/41 read:

| `library_max` | molecules | rows in file | `processed` |
|---|---|---|---|
| **exactly 0.0** | 388 | 1 each (the leader, `baseline_rank=1`, `main_rank=0`) | `False` |
| **exactly 1.0** | 12 | all 25 (`baseline_rank` 1–25) | `True` |
| in 0.6–0.825 | **0** | — | — |

Histogram over `[0, 0.3, 0.6, 0.7, 0.825, 0.9, 1.0]` = `[388, 0, 0, 0, 0, 12]`.

Cross-tabbed against "does any candidate row in the evidence file have a spectrum in the shipped train
library" (261,867 structures): perfect diagonal, 400/400 — `library_max == 1.0` ⟺ the molecule is
itself in the library, `0.0` ⟺ the engine found no library candidate in its pool window and returned
the `if not sids: return 0.0` early exit. (For the 388 the file holds only the leader row — that is
all the frozen pipeline chose to emit for an unprocessed molecule — so the diagonal is exact on the
rows that exist, and the engine-side `0.0` early exit is the reason a middle value cannot appear.)
The statistic is a **membership test**, which is exactly how the notebook already treats it:
`_weak_group(..., lib_tau=0.825)` in cell 38 is a set test, and all four live shields sit at 0.90 —
values that are unreachable unless `library_max == 1.0` (`MASS_LIB_TAU`, `EXTLIB_LIB_TAU`,
`N1C_LIB_SHIELD`, `APRIOR_PROTECT_LIB`).

Three consequences:
- **Reach is the binding constraint.** A T13 rule would fire on **0 of 400** production molecules.
- Cell 38's own comment, written for `_weak_group`, already states the outcome the rule needs to
  reverse: *"in these lists the answer is at rank 1 or missing (ranks 2-25 hold about 0.001)"*.
- The 12-12 board gain came from this stratum and points the other way: `wcap` (0.543) was **raising
  the weak-slice cap 15 → 30** in cell 41's arm-b selection, i.e. more rank-1 swaps on
  `library_max < 0.825` lists helped — but the swap is chosen by the **neural challenger**, not by the
  library's nearest measured structure. The weak stratum pays for a spectral challenger; it does not
  pay for the library analogue.

---

## 2. Price on r5 clean — and the arithmetic that fixes the sign

Arm: insert the library hit at rank 1 on lists whose band value is 0.6–0.825 (insert, because on every
band list the hit is **not** already in the top 25: 0/4 loose, 0/2 production).

**Pointwise bound.** A rank-1 insertion (or a single move to slot 0) shifts every other item by one
rank at most. Therefore, per list:

| case | Δ MRR@25 |
|---|---|
| promoted structure **is** the truth (was rank `t`) | `+1 − 1/t` |
| truth present at rank `t`, promoted item is not the truth | `−1/(t(t+1))` — strictly < 0 |
| truth absent from the 25 | `0` |

There is no third term. The arm is a winner-take-all bet on `P(library hit == truth)`, and that
probability is **0 by construction** on this bench: the shipped library is built from `train.parquet`
structures and the r5-clean truth has a library spectrum in **0 of 116** lists (InChIKey-14 ∩ library
= 0 **and** the skeleton-10 prefix matches 0/116 — not a key-format artefact). `library_max` on r5
always returns a *neighbour*.

| arm | band | order | fires | fix | hurt | neutral | units | per list | half0 | half1 | null p_ge |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R1 | production `library_max` | san | 2 | 0 | 0 | 2 | **0.000** | 0.000 | 0.0 | 0.0 | 1.0 |
| R2 | production `library_max` | nn+pop | 2 | 0 | 0 | 2 | **0.000** | 0.000 | 0.0 | 0.0 | 1.0 |
| R3 | R2 + ≥4 matched peaks | nn+pop | 2 | 0 | 0 | 2 | **0.000** | 0.000 | 0.0 | 0.0 | 1.0 |
| R4 | R2 + 0.7–0.825 only | nn+pop | 1 | 0 | 0 | 1 | **0.000** | 0.000 | 0.0 | 0.0 | 1.0 |
| U1 | loose (`ac.direct_match`) | san | 4 | 0 | 0 | 4 | **0.000** | 0.000 | 0.0 | 0.0 | 1.0 |
| U2 | loose (`ac.direct_match`) | nn+pop | 4 | 0 | 0 | 4 | **0.000** | 0.000 | 0.0 | 0.0 | 1.0 |
| S1 *(sensitivity)* | un-normalised statistic, loose definition (first pass) | san | 13 | 0 | 3 | 10 | **−0.193** | −0.0017 | −0.169 | −0.024 | 1.0 |
| S2 *(sensitivity)* | same | nn+pop | 13 | 0 | 4 | 9 | **−1.511** | −0.0130 | −1.011 | −0.500 | 1.0 |

**0 fixes in every arm**, and the jitter control (2000 draws, random non-truth promoted on the same
fire count) beats or ties every one — `p_ge = 1.0` throughout, so none of these numbers can be mistaken
for a jitter artefact. Halves agree in sign (all zero, or both negative). The arm has no fitted
parameter (the band edges are the task's, not mine), so the control is a rank-permutation null on the
same fire count rather than a lambda grid; 2000 draws is 20× the required ≥100.

**The oracle is 0.000.** On all 4 loose / 2 production band lists the truth is absent from the 25
(`t = 0`, both orders). So even a rule that teleported the band's *truth* to rank 1 would score
**0.000 MRR units** — the band contains no recoverable mass at all, before charging for the lists where
it demotes a correct leader.

**Why the sensitivity rows exist, and why they are the honest risk number.** S1/S2 is the same code
path keyed on the *un-normalised* statistic — my first pass, before the L2 fix. Cosine on that scale is
the true value times ‖q‖ ≈ 1.1–1.7, so the same 0.6–0.825 window cuts a lower true-cosine slice and
fires on **13 of 116** lists instead of 4. On that wider population the truth *is* present on 3–4 lists
(rank 2, and rank 1 in nn+pop) and the arm loses **−0.193 / −1.511** units — the same magnitude as the
board's a1 probe (−0.012 on 0.531 ≈ −3 flips). So the band has two halves and both are bad: its true
population has nothing to win (0.000, ceiling 0.000), and the population a looser threshold reaches
loses at the board-probe rate.

---

## Idea 1 (rejected) — promote the near-miss library hit to rank 1

**Exact change on `kaggle/p531wcap`**, cell 33 (`_analog_overlay` — the one place the notebook holds
the library hit as a *structure*, via `ac.direct_match`). Three edits, no other cell touched:

```python
# cell 33, header constants
LIBNEAR_ON = True
LIBNEAR_LO, LIBNEAR_HI = 0.60, 0.825

# cell 33, replace line 115
-            dm, _ = ac.direct_match(lib, q)
+            dm, hit = ac.direct_match(lib, q)

# cell 33, insert immediately before the `if dm >= ANALOG_DIRECT_TAU ...` gate
+            if LIBNEAR_ON and hit is not None and LIBNEAR_LO <= dm < LIBNEAR_HI:
+                hk = ac.ik14(hit)
+                out = [hit] + [s for s in lst if ac.ik14(s) != hk][:24]
+                new.append(';'.join(out))
+                audit['libnear_rank1'] += 1
+                continue
```

**Price** (r5 clean): U1/U2 = **0.000 units**, 2–4 fires, 0 fixes, oracle 0.000; on the confident edge
S1/S2 = −0.193 / −1.511. Production reach: **0/400**.
**Risk:** zero upside by construction (§2: the promoted item is never the truth), so the only
non-zero outcomes are losses — measured at −0.19 to −1.51 depending on which side of the band the
threshold lands. On the board it would be a no-op (0 fires), costing a submission to learn nothing, and
any loosening to make it fire walks straight into a1's −0.012.

## Idea 2 (rejected) — spend the band on the tail instead of rank 1

The only variant that is not pointwise-negative: insert the near-miss hit at slot 25, so MRR@25 is only
affected when the evicted item was the truth.

**Exact change on `kaggle/p531wcap`**, same hook, slot moved:

```python
# cell 33, inside the same block
+            if LIBNEAR_ON and hit is not None and LIBNEAR_LO <= dm < LIBNEAR_HI:
+                hk = ac.ik14(hit)
+                out = [s for s in lst if ac.ik14(s) != hk][:24] + [hit]
+                new.append(';'.join(out))
+                audit['libnear_tail'] += 1
+                continue
```

**Price:** **0.000 units** — 2 fires, and on both the truth is absent, so nothing is evicted and
nothing is won.
**Risk:** it hands the analogue to the downstream 3–25 re-rankers (`FR325`, `APRIOR`, `UNIQ`), which
will then score a structure the library says is *not* the answer; and once the band is widened enough to
fire anywhere, the eviction cost stops being zero. This is the `co3`/`fl2` weak-tail-fill family that
already lost −0.007 each (`t12_tie.md:58`). It buys nothing for a real, if small, risk.

---

## What would have to be true to go

Any one of these, and none holds:

1. **The library entry could be the truth** — the r5 truth had library spectra 0/116; on the production
   bench a molecule is either inside the library (`1.0`) or has no library candidate at all (`0.0`).
2. **The band had a population** — 0/400 production molecules; 2/116 (production definition) and 4/116
   (loose) on the bench, and every one of those lists has its truth absent, so the ceiling is 0.000.
3. **The mover were the neural/spectral challenger rather than the library neighbour** — that is cell
   41's arm-b, already live, and where the 12-12 gain came from.

## Files

- `t13_libnear8.py` — final reconstruction (both definitions, notebook spectrum prep) + all prices.
- `t13_libnear6.py`, `t13_libnear7.py` — pool-restricted rebuild and the insert form.
- `t13_libnear.py` — the un-normalised first pass (source of the S1/S2 sensitivity rows).
- `work/t13_libnear_final.json`, `work/t13_libnear_final_stats.parquet` — every number above.
- `t13_semantics.py`, `t13_evrows.py` — the 400/400 cross-tab and the row/`processed` structure of the
  production column.

**Caveats.** The r5 prices use the shipped *consensus* library (`anlib/train_full.npz`: one spectrum per
InChIKey-14 + adduct) and the notebook's `modified_cosine`, not the engine's individual-spectrum library
and entropy-weighted `spmod.search`; r5 has no library stage, so every r5 price is a proxy with the
library guard open. The reach argument (§1) depends on neither: it is the engine's own column, read by
the notebook's own cells.
