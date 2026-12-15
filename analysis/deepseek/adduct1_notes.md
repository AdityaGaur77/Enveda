# Adduct agreement at rank 1 — is the dual-mode neutral-mass sync worth extending to the leader?

`analysis/deepseek/` · 2026-11-29 · read-only on `data/`; no Kaggle calls.

**Verdict: not worth building.** The check is already deployed for rank 1 in a stronger form (cell 20's
`v8 mass rank-1 rule`), and a mass check cannot fire on the pipeline's own lists: 98.0 % of all list candidates and
99.8 % of rank-1 candidates are already within 10 ppm of the true neutral mass, because candidate retrieval is
mass-windowed. Measured fire rate on the pipeline's own truth-labelled lists: **4 / 1,960 molecule-rows (0.20 %)**,
of which **2 (0.10 %)** have the truth in ranks 2-5. Expected MRR effect ≈ **+0.000 to +0.001**, against a
false-demotion risk of ≈ **−0.002** at the deployed 3 ppm tolerance. Both are inside the ±0.016 board noise and
below the 0.008 tie line.

---

## 1. What the deployed cell does (notebook cell 25, `_dual_mode_mass_sync`)

`kaggle/a511-nist/casmi26-a511-nist.ipynb`, cell 25, titled
`# ── Stage 6c: Dual-Mode Consensus Neutral Mass Synchronization (Ranks 2-25, Rank-1 Protected) ──`.

Sequence, exactly:

1. **Gate.** Skipped if `ENABLE_DUAL_MODE_MASS_SYNC` is false, and skipped in a fast commit run
   (`COMMIT_MODE == 'fast'` and no `PIPELINE_DONE`/`IS_RERUN`). Copies `submission.csv` to
   `submission_pre_dualsync.csv` first.
2. **Consensus neutral mass, per `molecule_id`.** Only molecules that have **both** `[M+H]+` and `[M-H]-` rows:
   ```
   nm_pos = (median(precursor_mz of [M+H]+) - 1.007276466812) * TIMSTOF_SCALE
   nm_neg = (median(precursor_mz of [M-H]-) + 1.007276466812) * TIMSTOF_SCALE
   avg_nm = 0.5 * (nm_pos + nm_neg)
   keep only if |nm_pos - nm_neg| / avg_nm * 1e6 <= 25 ppm     (spread_ppm_cap)
   ```
   `TIMSTOF_SCALE = 1 - (-1.5e-6)` bakes in the stack's −1.5 ppm timsTOF centre offset.
3. **Re-order ranks 2-25.** For a molecule in `dual_neutrals` with `len(cands) > 2`:
   ```
   leader = cands[0]                        # rank 1 is never touched
   for cand in cands[1:25]:                 # ranks 2-25 only
       if |exact_mass(cand) - avg_nm| / avg_nm * 1e6 > max_ppm:  demote
       else:                                                     keep
   new_cands = ([leader] + keep_rest + demote_rest)[:25]
   ```
   Demoted candidates are **appended after the keepers** (so they can be pushed off the end of the 25), and the
   whole thing is a stable partition, not a score change. Nothing is ever dropped: list length, uniqueness and
   non-emptiness are asserted before `to_csv`.
4. **Tolerance.** `DUAL_MODE_MAX_PPM = 3.0` (cell 3 config, passed in as `max_ppm`). So the check is *3 ppm*, not
   10 ppm, and the 25 ppm gate applies to the two-mode agreement, not to the candidate.
5. **Fail-open.** Any exception restores `submission_pre_dualsync.csv`; the layer is audited in cell 42 as
   `Stage 6c: Dual-Mode Mass Sync (<= 3.0 ppm, ranks 2-25)`.

### Which ranks it touches, and why rank 1 is excluded

- **Touches ranks 2-25 only** (`cands[1:25]`), and only for molecules with ≥3 candidates and both ionisation modes.
- Rank 1 is pinned in code (`leader = cands[0]`, `new_cands = [leader] + ...`). The author's reason is stated in
  the cell title ("Rank-1 Protected") and is the house rule of the whole stack, not an oversight:
  `NP_PROMO_MARGIN = None` ("strictly protects consensus Rank-1 leaders against false-positive demotions"),
  `PIN_OLD_LEADER = True`, `N1C_LIB_SHIELD = 0.90`, `APRIOR_KEEP1 = True`, `FR 3-25` locks ranks 1-2,
  `P5 Tail` inserts into ranks 3-25. Secondary channels are allowed to fix the tail, not the leader.
- Rank 1 is **not** unprotected in the mass dimension: cell 20 (`# ── v8: Guarded timsTOF Mass Rank-1 Rule`) is the
  rank-1 mass channel, and it uses the same physical quantity (see §3). So the design is "rank 1 is handled by the
  mass rule, ranks 2-25 by the mass sync", not "rank 1 has no mass check".

---

## 2. Measurements

### 2a. `data/train.parquet`, grouped by `inchikey14` (2,539,608 rows → 275,810 structures)

Read with pyarrow, columns `inchikey14, adduct, precursor_mz, normalized_smiles, molecular_formula`; median
precursor per (structure, adduct); neutral = precursor − shift (the notebook's 10-shift table); truth mass from
`normalized_smiles` with RDKit `ExactMolWt` (108,196/108,196 parsed). Script: `work/adduct1_train.py`,
numbers: `work/adduct1_train.json`.

| quantity | value |
|---|---:|
| structures | 275,810 |
| unique (structure, adduct) pairs | 519,426 (414,257 on the known 10-shift table) |
| ≥ 2 distinct adducts | 151,289 = **54.85 %** |
| ≥ 2 *known-shift* adducts | 108,196 = **39.23 %** |
| both `[M+H]+` and `[M-H]-` (what the cell can use) | 80,533 = **29.20 %** |

Truth mass vs every adduct's neutral mass, per molecule (max |ppm| over the molecule's adducts):

| tolerance | truth fits **all** known adducts | dual-mode estimator (mean of the two modes) |
|---|---:|---:|
| 3 ppm | 83.04 % | **98.30 %** |
| 5 ppm | 96.15 % | 98.93 % |
| 10 ppm | **97.30 %** | **99.28 %** |
| 20 ppm | 98.13 % | 99.43 % |

So the task's expectation holds: **97.3 %** at 10 ppm over all adducts (99.3 % with the cell's own two-mode
estimator). The 2.7 % that fail are adduct mislabels: 2,922 failing molecules, and **964 of them (33.0 %)** are
explained by *exactly one* adduct being off while all the others agree within 3 ppm. The deployed 3 ppm tolerance is
calibrated for the two-mode consensus (98.3 % of truths pass), not for a per-adduct check (83 %).

### 2b. `data/test.parquet` (1,213 spectra, 400 molecules)

| quantity | value |
|---|---:|
| `[M+H]+` / `[M-H]-` spectra | 959 / 193 |
| other adducts | `[M+CH2O2-H]-` 31, `[M+Na]+` 22, `[M+NH4]+` 4, `[M+K]+` 2, `[M+Cl]-` 2 |
| ≥ 2 distinct adducts | 108 = **27.0 %** |
| both modes (the cell's denominator) | 84 = **21.0 %** |
| two-mode neutral spread | p50 1.2 ppm, p95 3.24, max 4.34 ppm |
| molecules passing the 25 ppm gate | 84 / 84 = 100 % |

Three quarters of the test file is out of scope for this cell by construction: 316/400 molecules have only one
ionisation mode. (Train has 2× the multi-adduct share because it carries dimer adducts — `[2M+Na]+` etc. — that
never occur in the test file; HANDOFF 11-28.)

### 2c. Can the check ever separate isomers? No — same formula is the same mass

25,287 molecular formulas in train contain ≥ 2 distinct structures. Exact mass computed per structure with RDKit:

- max within-formula spread = **1e-9 ppm** (float noise), p99 = 0.0, 47 % exactly 0.0.

A mass check is a *formula* check. Every isomer of a formula passes it identically; it can only ever reject a
*different-formula* candidate. That is not a hypothesis, it is arithmetic, and it is confirmed on 25k formulas.
Combined with §3 (95.6 % of the pipeline's rank-1 errors are same-formula), the ceiling of the idea is small.

---

## 3. Wrong-formula rank-1 rate, and the mass rank-1 rule that already exists

### 3a. Measured wrong-formula rate in the pipeline's own lists

18 `rank_rows.parquet` files (the v62/v65/v66/v69 truth-labelled full-pipeline simulations, 6 shards + 3 fair
subsets) = **1,960 molecule-rows**, each with `final_rank`, `is_truth`, `formula` per candidate.
Script `work/adduct1_rankrows.py`, `work/adduct1_gain.py`, `work/adduct1_window.py`; JSON `adduct1_rankrows.json`,
`adduct1_gain.json`.

| quantity | value |
|---|---:|
| rank 1 is the truth | 1,029 / 1,960 = 52.5 % |
| rank-1 errors | 931 |
| … same formula as the truth (invisible to a mass check) | 890 = **95.6 %** of errors |
| … wrong formula (the only class a mass check can see) | 41 = 4.4 % of errors = **2.09 %** of molecules |

This reproduces HANDOFF's independent "97 % of FPNet errors pick a same-formula isomer" (line 971).

### 3b. …and the list is already mass-windowed, so the check cannot fire on them

|ppm| of each candidate's formula mass vs the truth's formula mass (74,861 candidates):

| | p50 | p90 | p95 | p99 | max | ≤ 10 ppm |
|---|---:|---:|---:|---:|---:|---:|
| all list candidates | 0.00 | 4.78 | 7.43 | 11.03 | 18.73 | **98.06 %** |
| rank-1 candidates | 0.00 | 0.00 | – | 5.94 | 11.07 | **99.80 %** |

Of the 41 wrong-formula rank-1 candidates, **37 (90 %)** are already within 10 ppm of the true neutral mass: they
are near-isobaric substitutions that survived the retrieval mass window. Consequence, measured directly:

| | count | per molecule |
|---|---:|---:|
| check fires (rank-1 mass > 10 ppm from truth) | 4 / 1,960 | 0.20 % |
| … and the truth is in ranks 2-5 (the only case that pays) | 2 / 1,960 | 0.10 % |

These are the **final** lists (`final_rank` after VT / ExtLib / P5 / APRIOR / UNIQ / NPX / E180X), i.e. exactly what
a cell appended last would see — so the late stages that can still change rank 1 do not change the answer.

The candidate list is generated inside a mass window (max observed 18.7 ppm; 98 % inside 10 ppm). A 10 ppm check
applied *after* retrieval is therefore almost tautological. The only way to fire is when the *neutral-mass estimate*
is wrong — i.e. an adduct mislabel — which is exactly the case where the check also rejects the truth (§2a).

### 3c. The existing `v8 mass rank-1 rule` (cell 20) and how this idea differs

```
MASS_CENTER, MASS_FREE, MASS_FULL, MASS_W = -1.5, 3.0, 8.0, 0.15   # ppm of (exact - neutral)/neutral
MASS_LEAD_OFF, MASS_LIB_TAU = 5.0, 0.90
neutral per molecule = median over ALL adducts of (precursor_mz - shift)   # same 10-shift table
if library_max < 0.90 and |ppm(leader) + 1.5| > 5:
    promote the first of ranks 2-3 with |ppm + 1.5| <= 3
```
(A second copy of the same guard is inside cell 22's N-1c network re-rank, counted as `mass_guarded`.)

| | cell 20 mass rank-1 rule | this idea (sync at rank 1) |
|---|---|---|
| estimator | median neutral over **all 10 adducts** | **consensus of `[M+H]+`/`[M-H]-` only**, 25 ppm agreement gate |
| tolerance | leader > 5 ppm from centre, challenger ≤ 3 ppm | candidate ≤ **3 ppm** of the consensus |
| action | swap the leader with a fitting rank 2-3 | demote every non-fitting candidate in ranks 1-25 |
| guard | `library_max < 0.90` | none |
| coverage | all molecules with a neutral mass (400/400) | only the 21 % with both modes (84/400) |

The idea is the same physical test with a stricter estimator and a wider blast radius. Its only genuine addition is
robustness to a single mislabelled *non-dual* adduct — and that robustness is worth nothing at rank 1, because the
fire rate is 0.2 % either way.

Empirical record of the existing rule on the visible 400 (`work/klogs/p482-smoke/v8_report.json`): mass table
688 candidates, 447 penalised (>3 ppm), 420 beyond 5 ppm, 394 lists touched, **`leader_moves: 0`**. No rank-1
candidate on the visible test was more than 5 ppm off the neutral consensus. (Caveat: the rule only sees candidates
present in `neural_candidate_features.parquet`, 688 rows for 400 molecules, so this is consistent with, not proof
of, a zero fire rate.)

### 3d. Historical rank-1 arms

From the notebook's own 205-submission table (cell 54): letting a secondary channel touch rank 1 has been tried.
`APRIOR_KEEP1` True→False (the adduct-*pattern* prior may change rank 1) gained +0.001 / +0.004 / +0.000 on three
different bases; `network _NNET_LOCK1` True→False lost −0.004. A +0.004 MRR move on 400 molecules is ~1.6 rank-1
fixes. The whole junlaii v35 package that contains the dual-mode sync (dual-neural + dual-mode sync + adduct-aware
extlib) is worth **+0.001** over its base (0.510 → 0.511, cell 54 row 52). This idea is smaller than one of its three
components.

---

## 4. Verdict

**Do not build it.** Expected value, per 400 test molecules:

- **Gain ceiling** (fires and the truth is in ranks 2-5): 0.10 % × 400 ≈ **0.4 molecules**, each worth RR
  `1 − 1/r` ≈ 0.5-0.8 → **+0.0005 to +0.001 MRR**, and that assumes every promotion is the truth.
- **Cost** (truth demoted by an adduct mislabel at the deployed 3 ppm): 21 % dual-mode × 1.7 % truth-fails-3 ppm
  × 400 ≈ **1.4 molecules**, each losing ≈ 0.5 RR → **≈ −0.002 MRR**. At 10 ppm the cost drops to ≈ −0.0004.
- Net ≈ **0 at 10 ppm, negative at 3 ppm**. The 0.008 tie band and the ±0.016 board noise are an order of magnitude
  larger.

Structural reasons this is not a near miss:

1. Same formula = same mass (measured spread 0), and 95.6 % of rank-1 errors are same-formula. The check cannot see
   the error class that actually dominates.
2. Retrieval is already mass-windowed (98 % of list candidates inside 10 ppm), so a post-hoc mass filter on the list
   has almost nothing to reject; it can only fire when the *neutral mass itself* is wrong, and that is the case where
   it rejects the truth.
3. The rank-1 version of the check already ships (cell 20), on a broader adduct basis, and never fired on the 400
   visible molecules.
4. Only 21 % of test molecules have both modes, so even a perfect version covers a fifth of the file.

What would change this: a rank-1 channel that is *not* mass-windowed — late insertions (ExtLib promotion uses a
15 ppm gate, VT fill, P5 tail) can in principle put a leader 10-15 ppm off, but the sync runs at stage 6c, before
those stages, so it cannot see them; and EXTLIB's own 15 ppm gate is the natural place to tighten if that ever
matters. Widening retrieval past ~15 ppm would make the check non-tautological — and would also break the mass
prior, so it is a different project.

---

## 5. Step-5 gate: no cell was written

The task's step 5 is conditional ("Only if worth building"). The gate is not met, so **`kaggle/p500/adduct1_cell.py`
does not exist and was not created**, and no local harness on copies under `analysis/deepseek/work/` was built (there
is no cell to test). Everything written here is measurement code under `analysis/deepseek/`:

| file | what it is |
|---|---|
| `work/adduct1_train.py` → `work/adduct1_train.json` | train-side adduct/mass statistics (§2a, §2c) |
| `work/adduct1_test.py` → `work/adduct1_test.json` | test-side dual-mode counts (§2b); also tried to measure the fire rate on local submission files, which turned out to be single-guess probes ("C"/"CO" leaders), so that route was discarded |
| `work/adduct1_rankrows.py` → `work/adduct1_rankrows.json` | rank-1 accuracy and same-formula/wrong-formula error split (§3a) |
| `work/adduct1_gain.py` → `work/adduct1_gain.json` | fire rate and gain ceiling on the pipeline's own lists (§3b) |
| `work/adduct1_window.py` | how mass-windowed the candidate list is (§3b) |
| `work/_*.py` | throwaway inspection scripts (notebook cell dumps, greps, submission scans) |

Reproduce (Windows, from `C:\Users\adity\Downloads\Enveda`):

```
py -3.14 -X utf8 analysis\deepseek\work\adduct1_train.py      # ~4.5 min, 2.5 M rows, RDKit on 108k structures
py -3.14 -X utf8 analysis\deepseek\work\adduct1_test.py
py -3.14 -X utf8 analysis\deepseek\work\adduct1_rankrows.py
py -3.14 -X utf8 analysis\deepseek\work\adduct1_gain.py
py -3.14 -X utf8 analysis\deepseek\work\adduct1_window.py
```

`py -3.14` is used because RDKit lives there; `py -3.11 -I` has pyarrow/pandas/numpy but no RDKit.
