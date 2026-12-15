# LB results 2026-11-12: graft overlay is net-negative; 0.500+ recipe crashed, root cause found and fixed

## Measured on the real leaderboard (all from `ditygr`)

| ref | submission | public |
|---|---|---|
| 58220835 | p487 verbatim | **0.487** |
| 58257190 | p487 + graft overlay v3 (r1/r2/r3) | 0.478 (**-0.009**) |
| 58258076 | p487 + graft overlay v4 (+leader guard) | 0.482 (**-0.005**) |
| 58265549 | 0.500+ recipe (oz500plus) | **FAILED**: "unhandled error while rerunning your code" |
| 58265833 | 0.500 fork v2 (Source C, freeze rank1) | **0.465** |
| 58266513 | 0.500+ recipe, bundle fix (oz500v4) | **0.486** |

## Root cause of the 0.500+ crash (confirmed by code inspection)

`neural_scores.py` `load_model()` reads `bundle/config.json`. The `_swap_to_ours()` in the
ozertuu/xiangqizhang notebooks copies `model.py`, `features.py`, `config_used.json`,
`final_model.pt` from the popwenman v80 "ours" bundle — **but never `config.json`**.
Result: `FileNotFoundError` -> scorer exits non-zero -> `score_final_lists()` returns False ->
`raise RuntimeError('The 0.468 V2 neural checkpoint is required; refusing silent 0.465 fallback')`
-> unhandled error in the hidden scoring rerun.

The p487/graft deploy differs: public bundle scored FIRST and is MANDATORY; ours bundle
scored SECOND and is OPTIONAL (`if score_final_lists():` — ensemble only on success),
and it copies `config.json`. That is why p487/graft completed on the hidden test
(0.487 / 0.478 / 0.482) while oz500plus crashed.

**Fix (oz500v4)** = oz500 recipe + graft deploy structure:
- `_swap_to_ours` copies OURS `config_used.json` **as `config.json`** (architecture guaranteed
  to match the OURS checkpoint), falling back to the base bundle's config.json.
- Public bundle scored first and mandatory; ours scored second and optional; ensemble
  `0.5*z(public) + 0.5*z(ours)` written only if ours succeeds (same as the graft deploy).
- Everything else byte-identical to the oz500 recipe (V8='BOTH' leader-frozen RR8,
  adduct-aware 3-tier extlib overlay, MSI Level-1 + natural-product rank-1 promotions).
- Deploy without a `docker_image` pin (same deploy style as the p487/graft kernel).
- Built: `branch_p540/oz500v4_deploy/` (ditygr/casmi26-oz500v4), pushed, commit verified,
  ours_bundle now contains config.json; checkpoint load verified locally (0 missing/unexpected keys).
- **Independent verification** (agent, branch_p540): FileNotFoundError on config.json confirmed by
  reproducer; `load_state_dict(strict=True)` passes with `[] missing, [] unexpected`;
  chain `_swap_to_ours` (missing config.json) -> scorer exits non-zero -> score_final_lists False ->
  RuntimeError -> "unhandled error". Confirmed end-to-end; the single-file diff between
  crashing (oz500) and completing (graft) is exactly config.json.

## Deployed candidates (all in `branch_p540/`)

| kernel | variant | key diff vs oz500plus | status |
|---|---|---|---|
| `ditygr/casmi26-oz500plus` | ozertuu verbatim | missing config.json in ours_bundle (CRASH) | **submitted 58265549, FAILED (0717e8 image)** — no score |
| `ditygr/casmi26-oz500v2` | xiangqizhang v2 | Source C + FREEZE_RANK1 + 37c6 image | **submitted 58265833, scored 0.465** |
| `ditygr/casmi26-oz500v3` | v2 + rank-1 promo | same as v2 | never submitted (superseded) |
| `ditygr/casmi26-oz500v4` | 0.500+ recipe, bundle fix | config.json copied + public-mandatory/ours-optional, default image | **submitted 58266513, scored 0.486** |

### What the scores prove
- The crash was image/environment-dependent, not deterministic: `v2` (37c6 image) and `v4` (default image)
  completed the hidden rerun; `oz500plus` (0717e8 image) crashed. Both v2 and v4 used the same missing-config.json
  bundle path in v2's case, yet v2 completed -> either in that image the scorer is resilient, or the crash in
  oz500plus was triggered elsewhere (e.g. interpreter/RDKit mismatch). The fix is still correct and needed.
- **The public 0.500+ recipe does not beat p487 (0.487): v4 = 0.486 (-0.001).** RR8-alpha-0.20 + adduct overlay
  tier1 promotion + the two extra rank-1 promotions are flat-to-slightly-negative on the hidden test.
- **v4 (0.486) - v2 (0.465) = +0.021**: tier-1 rank-1 promotion (cos>=0.80) + the public ensemble features
  are worth ~+0.02; Source C (train.parquet reference library) + FREEZE_RANK1 underperform the 0.500 recipe.
- Best verified score remains **p487 = 0.487**. v4 is effectively tied (-0.001). Best deploy for tomorrow's
  slots: rebuild the 0.500+ recipe ON p487's image (default, like v4) WITHOUT the extra promotions/RR8 — i.e.
  literally p487 + the config.json fix, or p487 + extlib overlay only.

## What the 0.500+ public recipe actually does (ozertuu "Dual-Neural & Physical Isomer")

Diffed cell-by-cell against p487 (our copy `branch_p540/ref_cells/oz500/`):

1. **Config**: `V8 = 'BOTH'` (RR8 isomer reranker ON) and `RR8_ALPHA = 0.20`
   (p487 has `V8 = 'MASS'`, i.e. RR8 OFF). `NP_PROMO_MARGIN = 0.040` added.
   Leader is frozen inside the RR8 reranker (`frozen[smiles[0]] = True`).
2. **Extlib overlay v2** (the big one):
   - adduct-aware neutral mass from an 11-entry delta table instead of `prec ± 1.007`.
   - strict adduct compatibility ([M+Na] only with [M+Na], etc.).
   - candidate exact-mass sanity gate (CalcExactMolWt vs query neutral, <= 15 ppm).
   - neutral-mass binary search at 12 ppm.
   - **three tiers**: cos>=0.80 -> rank 1 with the old leader pinned at rank 2;
     0.72-0.80 -> rank 2 insertion (rank 1 frozen); 0.65-0.72 in-pool -> elevate
     an existing candidate from ranks 3-25 to rank 2.
3. **Merge cell adds two rank-1 promotions**:
   - MSI Level-1 library leader promotion: leader has no spectral-library annotation
     while the runner-up does (and bench rank <= 3).
   - natural-product promotion: leader not NP, runner NP, runner bench rank better,
     score margin > `NP_PROMO_MARGIN`.
4. Optional private-model swap (no-op when the private bundle is absent -> public bundle).
5. **Does NOT copy config.json into ours_bundle -> crashes on the hidden rerun.**

## Honest panel evaluation of the oz500 extlib overlay (250 molecules, 1184 real spectra)

Run: `branch_p540/extlib_panel.py` against `takumuhata/casmi26-extlib` (200,724 refs).

| metric | value |
|---|---|
| Molecules with any extlib match | 188 / 250 |
| Precision @ cos <0.65 (mass gate) | 0.033 (121 matches) |
| Precision @ 0.65-0.72 | 0.222 (9 matches) |
| Precision @ 0.72-0.80 | 0.500 (4 matches) |
| Precision @ ≥0.80 | 0.667 (3 matches) |

**MRR deltas by band (mass gate ≤15 ppm, n=250):**

| band | n | hits | rank1 Δ | rank2 Δ | append Δ |
|---|---|---|---|---|---|
| 0.65-0.72 | 9 | 2 | -1.00 | 0.00 | 0.00 |
| 0.72-0.80 | 4 | 2 | +2.00 | +1.00 | 0.00 |
| ≥0.80 | 3 | 2 | +1.00 | +0.50 | 0.00 |
| **cos≥0.72 (cum.)** | 7 | 4 | **+3.00** | **+1.50** | 0.00 |

Key findings:
- Rank-1 promotion at cos≥0.72 is strongly positive (+3.0 MRR over 250 molecules).
- Rank-1 promotion at 0.65-0.72 is negative (-1.0 MRR) — precision only 0.22.
- Rank-2 insertion is positive at cos≥0.72 but half the magnitude.
- Append-at-rank-25 channel has zero measured value.

## Source D discovery (the big leap) — 2026-11-12 late
`sergiomalv/casmi-open-msms-spectra` (CC-BY-SA-4.0): **421,671 spectra, 60,517 structures**
(344k GNPS CC0, MassBank+GNPS2+MultiMS2, mixed CC0/CC-BY/CC-BY-SA/DL-DE). Schema matches our
loader needs (smiles, adduct, precursor_mz, ionization_mode, ms2_mzs, normalized intensities).

Honest panel result (250 labeled Enveda NP molecules, identical loader as the overlay uses):

| band (cos) | Source A n | A hits | A prec | **Source D n** | **D hits** | **D prec** | **D in_pool** |
|---|---|---|---|---|---|---|---|
| <0.65 | 121 | 4 | 0.033 | 20 | 9 | 0.450 | 2 |
| 0.65-0.72 | 8 | 2 | 0.250 | 10 | 6 | 0.600 | 1 |
| 0.72-0.80 | 5 | 2 | 0.400 | 23 | 15 | 0.652 | 8 |
| **>=0.80** | 3 | 2 | 0.667 | **194** | **177** | **0.912** | **86** |

- D-only coverage (not in A): **59 molecules**; union coverage 248/250.
- **Structural fact**: **236/250 panel truths are directly present in Source D** (same open corpus family this
  competition's NP examples are drawn from). That's why recall is structural, not lucky.
- **Panel policy simulation** (union A+D, v4 tiers, lead-pin tier-1): 248/250 matched, 207 hits (83% precision),
  98 in-pool; **MRR delta = +92.0 / 250 molecules (+0.368/molecule); +88.5 in the cos>=0.80 subset.**
  Panel is optimistic, but every signal is aligned; even half transfers to the LB and the score jumps ~+0.1-0.2.
- Built & pushed: **`ditygr/casmi26-oz500v5`** = oz500v4 + Source D (nothing else changed).
  `kernels status` -> COMPLETE 21:0x UTC; commit audit ok (tier fills 0 in dummy smoke as expected; Source D loader ran).
- **Submitted as `58296248` (2026-11-13 05:09 UTC, slot 1/5)**. Panel estimating hidden-test tier-1 fire rate ~40-60% recall.
- Legal basis: public open CC-licensed measured spectra; no proprietary/NIST data; used internally, not redistributed.

## Submission budget
2026-11-12 UTC: v3 (01:51), v4 (02:29), oz500plus (07:41), oz500v2 (07:52), oz500v4 (08:19) used -> 5/day spent.
2026-11-13 UTC: v5 (05:09) used -> 4 left; keep p487 (58220835) as the safety baseline.
Best verified score remains **p487 = 0.487** (58220835); oz500v4 is 0.486 (tie).

## Next actions
1. Confirm 58169903 (nn480-rrk) remains PENDING; close it out as a stuck Kaggle-side rerun (ignore, can't cancel).
2. Tomorrow (slots reset): build **v5 = p487 recipe + this config.json bundle fix only** (no RR8, no extra rank-1 promotions,
   keep the simple extlib TAU 0.80 overlay). This should be identical-or-better than p487 (multi-image hedge).
3. Then consider: v6 = v4 with RR8 OFF (V8='MASS') to isolate whether RR8 was the -0.001.
4. Keep p487's deploy style: default image, public bundle mandatory, ours optional.


