# Rank-2 writer map for `a511-nist`

Scope: `kaggle/a511-nist/casmi26-a511-nist.ipynb` (0.511). Cell numbers are **zero-based JSON indices** (same convention as `r1map.md`). Rank 2 is worth 0.5, rank 3 0.33; the slot change of one molecule is ±0.167. Calibration for everything below: public LB ≈ 125 molecules, **one rank-2→1 move = 0.004, rerun noise ≈ 0.002, deltas < 0.008 are ties** (`HANDOFF.md:1489,1661`). Baseline P(rank 2 right) ≈ **0.08** per the task brief (`TASK_EXTPREC_AB.md:20`); the research-scan decomposition ("44% right at rank 1, ranks 2-5 worth ~0.037", `HANDOFF.md:1636`) implies ~0.03 — so break-even for any rank-2 replacement is **0.03–0.08**.

## 1. Every code path that writes rank 2 (run order)

| # | Cell / writer | Exact live gate, and what lands at rank 2 | Audit |
|---|---|---|---|
| 1 | **15 — frozen pipeline + dual-neural CUSTOM** | `VARIANT='CUSTOM'`, `w_top=0.25, w_mid=0.75`, `RRF_OFFSET=3`, `rescue=0`. Rank 2 = argmax over the non-leaders of `1/(3+base_rank) + 0.75/(3+neural_rank)`. This *defines* the "old rank 2" every later writer displaces. | `variants/consensus_report.json` |
| 2 | **16 — Spectral Parallax** (`PHYSICAL=True`, `allow_top=True`) | (a) top-1 move `result.remove(winner); result.insert(0,winner)`: winner from old ranks 2–6 → slot 0, **demoted leader always lands at rank 2** (gates: leader `library_max<.87`, ≥3 spectra, same formula, `frag_new≥.27`, margins `.095/.028`, energy votes `≥.70` with each win `>+.025`, neural `≥.23 SD`, `neural_cos≥+.003`, `neural_fp≥−.012`, supports/simulator votes). (b) adjacent-swap loop `for i in range(2,…)` swaps `result[1]↔result[2]` (and deeper) when same formula, `frag_new` gap `≥.085`, `frag_old≥.015`, energy `≥.65`, neural `≥−.08 SD` — a direct rank-2 write. | `spectral_parallax_report.json`, `spectral_parallax_audit.csv` |
| 3 | **18 — provenance** | `PROVENANCE=False` — dormant, no write. | — |
| 4 | **20a — Variant-M merge** (`FRAG_ON_V2=True`, `PIN_OLD_LEADER=True`) | On physical-promotion rows (`P[0]!=V[0]`, `P[0]∈C`): leader = `P[0]`, rest = CUSTOM minus it, re-sorted by RRF+DocPrior (`POP/SPEC/NP=0.12`, `LIB_HIT_GATE=0.78`) + mass penalty (`MASS_W=0.15`), **then `rest=[V2_old_leader]+rest` — the just-demoted V2 leader is pinned at rank 2**, displacing the neural-best rest[0]. No-promotion rows: rank 2 = sorted rest[0]. | `merge_report.json` (`old_leader_pinned`, `leader_moves`) |
| 5 | **20b — NP promotion** | `NP_PROMO_MARGIN=None` — dormant; if enabled it would put the runner at 0 and the old leader at rank 2. | — |
| 6 | **20c — v8 mass rank-1 rule** (`MASS_ON=True`) | Leader `>5 ppm` off center (`MASS_LEAD_OFF=5.0`) with `V8_LIB<0.90`: first of ranks 2–3 within `MASS_FREE=3.0` of `MASS_CENTER=-1.5` → slot 0; **demoted old leader at rank 2 in both cases** (`_l=[_s]+[x for x in _l if x!=_s]`). Fires ≈0.2% (`adduct1_notes.md`: 95.6% of rank-1 errors are same-formula isomers, 99.8% of leaders within 10 ppm). | `v8_report.json` (`mass_lead.leader_moves`), `submission_before_mass_lead.csv` |
| 7 | **20 — K14 dedup** (`ENABLE_K14_DEDUP=True`) | Scorer-exact dedup keeps first occurrence: **if old rank 2 is a duplicate key, old rank 3 becomes rank 2**. Refills (V2/CUSTOM → neural-ranked outsiders → LOTUS) append at tail only; the leftover refill is by string (`audits1130.md` finding 3) but never reaches rank 2. | `merge_report.json` (`dedup_swaps`, `outsider_fills`, `lotus_fills`) |
| 8 | **22 — Omni-adduct N-1c** (`N1C_LAM=0.35`, `N1C_TAU=0.60`, `N1C_LIB_SHIELD=0.90`) | Needs a test-test edge (same-adduct mod-cos ≥ .60, ≥6 peaks). Shielded rows (`lib_max≥.90`): **ranks 2–25 re-sorted by `z(-ln rank)+0.35·z(N)` → a new candidate takes rank 2**. Unshielded: whole-list sort, then the second mass guard (5/3 ppm) can demote the new leader to rank 2. | none (`submission_pre_n1c.csv`, stdout `changed/top1_changed/mass_guarded`) |
| 9 | **24 — N-1c D-L1** (`N1C_DL1_LAM=0.35`) | Two-pass `base+0.35·net` z-blend re-sorts the whole list, then `_dl1_lock_rank1` re-inserts the original leader at 0 → **rank 2 = whatever the blend ranked best among the rest** (any rank-3+ candidate the blend lifts above old rank 2). | `n1c_dl1_audit.json` (`top1_changed=0` by construction) |
| 10 | **25 — dual-mode mass sync** (`DUAL_MODE_MAX_PPM=3.0`) | Molecules with both `[M+H]+` and `[M-H]-` (spread ≤25 ppm): `cands[1:25]` partitioned keep(≤3 ppm)/demote(>3 ppm), order kept inside groups → **if old rank 2 is >3 ppm off the dual consensus, old rank 3 becomes rank 2**. | none (stdout `demoted`; `submission_pre_dualsync.csv`) |
| 11 | **27 — ExtLib overlay** (`EXTLIB_TAU=0.80`, `EXTLIB_TIER2_TAU=0.72`, `EXTLIB_K=4`, 15 ppm, shield `lib_max≥0.90`; Sources A+B, Source C off, strict precursor) | (a) Tier-1 (`cos≥.80`): hit → slot 0, **old leader pinned at rank 2**. (b) **Tier-2 hedge (`0.72≤cos<0.80`, `match_k14` non-empty): no-op if the hit's K14 already sits at ranks 1–2; else a deeper same-K14 candidate is moved to rank 2, otherwise the library SMILES is inserted at rank 2 — old rank 2 → rank 3 in both cases.** (c) Known defect (`audits1130.md` finding 1): `_to_k14` lacks `RemoveStereochemistry`, so the tier-2 insert can be a **metric-duplicate (dead rank-2 slot)** and the rank-1/2 equality checks can miss; raw-vs-canonical key mismatch measured 0.95% on 40k train SMILES. | `apex_extlib_audit.json` (`tier2_hits`, `tier2_moved`), `submission_pre_apex_extlib.csv` |
| 12 | **29 — P5 tail** (`ENABLE_P5_TAIL`) | Inserts only at `rank = 2+j ≥ 3`; asserts `ng[:2]==og[:2]`. **Not a rank-2 writer.** | `p5tail_audit.json` (`inserted_rank3/4_10/11_25`) |
| 13 | **31 — FR 3-25** (`ENABLE_FR325`, `FR325_W=3.0`, `_F3_KEEP=2`) | `_f3_blend` returns `lst[:2] + sorted_tail`; `_f3_same` asserts `new[:2]==old[:2]`. **Not a rank-2 writer** (writes rank 3). | `fr3to25_audit.json` (`rank3_changed`) |
| 14 | **33 — APRIOR** (`KEEP1=True`, `APRIOR_LAM=0.5`, `APRIOR_GAMMA=1.5`) | Full-list sort by `−1.5·ln(rank)+0.5·adduct_loglik`, leader restored → **rank 2 = best adduct-likelihood among ranks 2–25** (a rank-3+ candidate with a better loglik displaces old rank 2). Gate: molecule's observed adducts ∩ the 7 target adducts ≠ ∅. | `aprior_audit.json` (`changed_lists`, `top1_changed`) |
| 15 | **35 — UNIQ** (`TAU_OWN=0.60`, `DELTA=0.05`, `SINK=0.85/0.10`, `DELTA_FP=0.0`, `FP_TOP=3`) | (a) Duplicate-claimant swaps (ref or FP path) exchange **ranks 1↔2** on non-owner claimants: the demoted leader lands at rank 2 and the old rank 2 becomes leader. (b) **SINK**: any position ≥1 whose K14 is single-handedly owned elsewhere with owner ref-cosine ≥0.85 and own cosine ≤ owner−0.10 is moved to the tail → **if rank 2 sinks, old rank 3 becomes rank 2**. | `uniq_audit.json` (`demoted`, `demoted_fp`, `sunk`, `sunk_ids`) |
| 16 | **37 — NPX** (`NPX_RANK1=True`, `LEAD_MAX=0.02`, `ALT_MIN=0.60`, `ALT_DEPTH=5`, `LAM=0.35`, `GAMMA=1.5`, `CLIP=4`) | Head swap (leader `p<0.02`, not in NP table, first of ranks 2–5 table-verified with `p>0.60`): alt → rank 1, old leader into the rest sort with rest-score `0.35·logit(p)≈−1.4` → **usually keeps rank 2** (beaten only by candidates with `p_np ≳ 0.19`). No-swap rows: the `−1.5·ln(rank)+0.35·logit(p)` rest sort can lift a deep NP-like candidate to rank 2 (e.g. rank 3 with `p≈1` scores −0.25 vs old rank 2's −1.04+0.35·logit(p2)). Execution gate: holdout AUC ≥ .90, ≥50 NP examples, median p ≥ .60. | `npx_audit.json` |
| 17 | **39 — NPF** (gates: ≥100 family examples, holdout acc ≥ .60, max |ln ratio| ≥ .25) | Ranks 2–25 stable re-sort by `−1.5·ln(rank)+0.35·family_score` (clip ±2), rank 1 fixed → **a deep candidate in a favoured biosynthetic family can take rank 2**. | `npf_audit.json` |
| 18 | **40 — E180X** (`E180X_TIER_B=True`) | Stable partition unflagged → tier B → tier A; leader pinned when it is not tier A. **Rank 2 = first unflagged (else first B)** whenever the current rank 2 is flagged — this also *sinks* a tier-B-flagged rank-2 insert from writer 11 (a GNPS-sourced library hit is usually a train key → tier B) unless the structure is NP-flagged. | `e180x_audit.json` (`lead_a`, `flagged_a/b`, `top1_changed`) |
| 19 | **53 — VT tier** (`VT_RULE = mode 'score', c1=1.5, c=1.0, pmin=1, kmax=1, fill=[3,8], strat='notrestpos', cmp1=True`; stratum = `lib_max≥0.825` OR ExtLib changed rank 1 (pre-UNIQ) OR a negative spectrum) | At most ONE score insert (`kmax=1`), rank-1 slot at `c1=1.5`, later slots at `c=1.0` (`vt_core.merge` L296–317): (a) channel best `> tz[0]+1.5` → channel at rank 1, **demoted leader at rank 2**; (b) else channel best `> tz[1]+1.0` → **channel candidate inserted at rank 2**, old rank 2 → 3; (c) otherwise the insert lands at rank ≥3. The `fill=[3,8]` block keeps the tower's own ranks 1–2 in `head` (`cut≥2`, L309–312) and **cannot write rank 2**. | none (`vt_lists.json`, `submission_before_vt.csv`, stdout first-insert histogram) |

**Checked and not rank-2 writers:** 20 backfill fills (tail only), 29 P5, 31 FR 3-25, 42–51 reporting, `tautomer_aggregated_planar_voting` (dead code). Cells 16's rank-2 effects are mostly *transient*: cell 20a keeps only `P[0]` from the Parallax output and rebuilds the rest from CUSTOM, so only the rank-1 move survives the merge.

**Order matters:** 15 → 16 → 20 → 22 → 24 → 25 → 27 → (29, 31 no-ops) → 33 → 35 → 37 → 39 → 40 → 53. Every later writer can overwrite an earlier rank-2 write; the tier-2 hedge's write (11) survives to the final file only if the hit structure is NP-flagged or absent from the train-key sets (else 40 sinks it), not UNIQ-sunk (15), and VT (19) doesn't fire on that molecule — its effective share is well below its fire share.

## 2. Measured precision per writer, and whether it is leak-free

| Writer | Best measurement found | Leak-free? |
|---|---|---|
| 15 RRF/CUSTOM | V1 `.466` / V2 `.468` / CUSTOM `.472` (notebook cell 54). | No — public LB, adaptive. |
| 16 Parallax | Physical-only arm `.470` = **−0.003** on the older p464 line (`HANDOFF.md:169`); the notebook's +.005 is the merged chain (cell 54). No per-move precision, no fire count on file. | No — public LB, adaptive. |
| 20a pin (`PIN_OLD_LEADER`) | None found. Only the merged-chain +.005 (adaptive) exists; the pin itself was never measured. | — |
| 20c mass rule | Visible-400 `leader_moves=0`; 1,960-row simulation: 4 leaders >10 ppm (`adduct1_notes.md:163-190`). Fires ≈0.2%. | Partially — simulation on train-duplicated visible test, not a clean validation. |
| 20 dedup | Metric-exactness verified against the pinned scorer (`audits1130.md` §2–3); orel1986 arithmetic: a duplicate-key slot is worth 0. | Yes (invariant), but no per-fire precision. |
| 22 N-1c | Offline OOF on hardbench (1,651 edges): LAM 0.35 = −0.0004 NP / +0.0007 tims, CIs span 0; LAM ≥0.5 all negative (`HANDOFF.md:1367-1373`). Public +.004 at 0.35 vs 0. | Offline judge is leak-free-ish (OOF, not the deployed stack); LB arm adaptive. |
| 24 D-L1 | None independent; shipped inside the v26/v27 chain (0.494). `top1_changed=0` by construction. | — |
| 25 dual-sync | Notebook-comment only: the dual-mode stack ≈ +0.001 on the board (0.510→0.511, `cespread_notes.md:133`). | No. |
| 27 Tier-2 hedge | **Leak-free band precision (12,000 queries, Source C, `extprec.md`): [0.78,0.80) 0.102, [0.75,0.78) 0.044, [0.72,0.75) 0.036 → pooled 11/201 = 0.055**; validation subset 3,000: 2/21 hits across all six bands (both ≥0.75). Sources A+B pilot (n=200, `extprec_ab_summary_pilot.json`): A 5 hits/0 correct, B 15/0, `truth_in_lib=0.0`; full 12k A+B run still in progress (`extprec_ab_session.log`, and its A+B combined row shows a possible merge bug: 5 hits vs B's 15). LB: Source C on at 0.78 = **0.490** (−0.021, confounded with the whole Source-C switch); `.85→.80` +.006 was a rank-1 arm. | The offline band precision is leak-free (own deck, scorer-key truth); all LB numbers adaptive. |
| 27 stereo key | Raw≠canonical 0.95% of 40k train SMILES; scorer ships a regression test for exactly this class; 11-08 audit found 0/300 duplicates on the older stack (`audits1130.md`). | Yes. |
| 33 APRIOR | Stack +.003 (`.495→.498`); weight arms flat/closed (ap8 0.502); `keep1off` arm submitted 12-01 (59181774, pending). No per-fire precision. | No. |
| 35 UNIQ | Upstream FPNet owner-correct **80% on 307 held-out duplicate-isomer pairs** (`diff511_raw.txt:1213-1237`); stack +.003. Sink itself unmeasured. | Upstream held-out claim, not independently verified; LB adaptive. |
| 37 NPX | Package `.500→.505`; `_NPX_ALT_MIN 0.64` arm = 0.511 (=) (59133280). Head-swap precision never measured. | No. |
| 39 NPF | None standalone in this notebook (arrives via the ozertuu 0.510 line; np6/np10 were different knobs, both ties). | — |
| 40 E180X | +.001 (`.498→.499`), notebook prose. | No. |
[line removed for the public release: account or credential note]

Cautionary calibration: the best-measured leak-free rank-2 rule this repo ever built (cespread unanimous per-spectrum veto, OOS +0.007 CI [+0.001,+0.013], fires 4–6%, rank 2 right 59–68% when it fires — `cespread_notes.md`) scored **0.503 (−0.008)** on the board and was closed. Any single-submission rank-2 delta is unresolvable; the case for removing a writer must rest on non-positive expectation, not on a promised gain.

## 3. The two rank-2 writers that look like wasted slots

### Pick 1 — the `EXTLIB_TIER2_TAU = 0.72` rank-2 hedge (cell 27, set in cell 3)

The hedge writes rank 2 from the measured-worst cosine band. Pooled leak-free precision of `[0.72,0.80)` is **0.055** (12k, Source C) — below the 0.03–0.08 break-even range's upper end and equal to it at best; on the Sources-A+B pilot (the libraries the live hedge actually uses) it is **0/20 hits correct with `truth_in_lib=0.0`**. Its fire share is ≤1.7% (201/12,000 Source-C analogue), further reduced by the K14-at-ranks-1-2 no-op, the 0.90 shield, and E180X/UNIQ/VT overwrites. The board already vindicates the direction: weak library hits at relaxed thresholds = 0.490 (ext2 arm). The `notier2` variant (`EXTLIB_TIER2_TAU=None`) is already built and queued by watcher b7yqrngge — this pick endorses reading its score.

Exact one-time string replacement (cell 3, L54):

```text
OLD: EXTLIB_TIER2_TAU = 0.72       # Tier-2 Rank-2 hedge for cosine in [0.72, 0.80) (Rank 1 kept; zz3t3rn41 / goodpjw2008)
NEW: EXTLIB_TIER2_TAU = None       # Tier-2 hedge OFF: [0.72,0.80) band precision 0.055 (extprec.md 12k, leak-free) vs ~0.08 break-even; A+B pilot 0/20
```

Cell 27 already handles `None` (`TIER2_TAU=None → gate_tau=TAU=0.80`, tier-2 `elif` skipped), so rank 1 is untouched and `V28_PARITY_ROLLBACK` already ships this state (0.495 base, confounded).

**Expected effect (task formula, gain of switching OFF = [P(old rank 2 right) − P(new rank 2 right)] × 0.5 × share):**
- Source-C numbers: (0.08 − 0.055) × 0.5 × 0.017 ≈ **+0.0002**.
- If the A+B pilot carried over (P(new)≈0, fire ≈10%): up to (0.08 − 0) × 0.5 × 0.10 ≈ +0.004 — unlikely on the NP-heavy hidden test where GNPS coverage is better.
- Honest statement: **+0.000 to +0.0004, i.e. at or below the ±0.002 noise floor; never positive in expectation under any leak-free measurement we have.** The stronger arguments are that the slot is bought at ~zero value and that switching off also removes the hedge's exposure to the stereo-key dead-slot defect below. Note the hedge *inserts* (old rank 2 → 3), so the per-fire downside when the old rank 2 was the truth is 1/6, not 1/2 — the task's slot formula is the conservative bound, and it is the same convention `extprec.md` used ("a tier-2 band is worth ~nothing at rank 2").

### Pick 2 — make Stage 7's key scorer-exact (cell 27, `_to_k14`) so the hedge can never spend rank 2 on a metric-duplicate

`audits1130.md` finding 1 (measured, leak-free): `_to_k14` canonicalises **without `RemoveStereochemistry`**, so on the stereo-pinned tautomer class the tier-2 branch's `match_k14 in curr_k14s[2:]` / insert tests disagree with the scorer — the hedge can insert a candidate the scorer considers **already listed**: a guaranteed-dead rank-2 slot that also pushes every distinct candidate below it down one rank. Measured basis: 0.95% raw-vs-canonical mismatch (40k train SMILES), scorer regression test for exactly this class; 0/300 duplicates on the older 11-08 stack, but tier-2 + VT are new insertion layers since. Weakly dominant: a freed slot can only be refilled by a distinct key, and no correct promotion is lost (both affected candidates share one scorer key).

Exact replacement (cell 27, `_to_k14` inner try-block):

```python
OLD:
      try:
        mol = Chem.MolFromSmiles(smi)
        _k14_cache[smi] = Chem.MolToInchiKey(_taut_enum.Canonicalize(mol))[:14] if mol is not None else ''
      except Exception:
        _k14_cache[smi] = ''
NEW:
      try:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
          Chem.RemoveStereochemistry(mol)                       # match the scorer (audits1130 Change 1)
          _k14_cache[smi] = Chem.MolToInchiKey(_taut_enum.Canonicalize(mol))[:14]
        else:
          _k14_cache[smi] = ''
      except Exception:
        _k14_cache[smi] = ''
```

**Expected effect:** 0 to +0.004 (most likely ≈0.000 given the 0/300 historical rate) — but strictly non-negative, and it also fixes the tier-1 branch's equality checks. Caveat: the queued `t88fn`/`t88f` arms bundle this fix with TAU 0.88 + 1% floor, so their scores cannot attribute the effect; a clean read needs this one-liner on the 0.80 base (or on `notier2`).

### Considered and rejected as picks

- **20a `PIN_OLD_LEADER`** (demoted V2 leader pinned at rank 2 after a physical promotion): conceptually the clearest "keep a demoted leader at rank 2" case, but it has zero measurements and zero on-file fire counts, and it is part of the chain that measured +.005 — switching it off is speculation, not a measured correction.
- **22/24 N-1c/D-L1 rank-2 re-sorts**: offline evidence ≈ 0 (CIs span zero), but the package is LB-measured positive and the re-sort is not rank-2-specific.
- **35 UNIQ sink / 37 NPX / 39 NPF / 40 E180X**: each has at least indirect package-level LB support (80% owner precision, +.005, family prior, +.001) — none looks like a wasted slot on current evidence.
- **53 VT rank-2 score insert**: gated at +1.0 window-SD over the tower's own rank-2 f.z; VT knobs are exhausted and the fill block is measured flat, not harmful.

## 4. Bottom line

Rank 2 is written by 12 live paths; only two have leak-free evidence pointing the wrong way, and both are in cell 27: the `[0.72,0.80)` tier-2 hedge (band precision 0.055 vs 0.03–0.08 break-even, 0/20 on the live sources' pilot) and the non-scorer-exact key that lets it (and the tier-1 branch) buy a dead slot. Both fixes are already represented on the board (`notier2`, `t88fn/t88f`); the map's contribution is the expected-effect arithmetic (+0.000 to +0.0004 for the hedge, 0 to +0.004 for the key, both below the noise floor) and the warning that rank-2 LB deltas are individually unresolvable — the cespread +0.007-OOS rule scored −0.008.

Reproduce the cell extraction: `py -3.11 -I -X utf8 analysis/deepseek/_r2_dump_all.py` (→ `_r2_cells.txt`), `_r2_vtcore.py` (→ decoded `vt_core.merge`), `_r2_parallax.py` (→ `parallax_physical.py` decision/apply).
