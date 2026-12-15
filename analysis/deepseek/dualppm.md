# DUALPPM — arm C46 (`DUAL_MODE_MAX_PPM 3.0 → 5.0`) on the p514-kz base

## VERDICT: NO-GO (three independent reasons; no patch issued)

1. **kz does not use `DUAL_MODE_MAX_PPM` anywhere.** Verified over all 30 cells of
   `kaggle/p514-kz/casmi26-p514-kz.ipynb`: no `dual_mode`, no `Dual-Mode`, no `dualsync`, no `Stage 6c`, no
   `DUAL_MODE_MAX_PPM` text in any cell (plain or encoded). The Stage-6c dual-mode mass sync exists in the
   a511-nist lineage (`a511-nist` cell 25, `_dual_mode_mass_sync`, knob read from
   `globals().get('DUAL_MODE_MAX_PPM', 3.0)`; config in cell 3) — kz's rebuilt pipeline dropped that cell
   (kz cell map: N-1c c17 → ExtLib apex overlay c18, nothing between). C46 was defined on the a511-style
   lineage, so on kz it is not a knob change but a **new-cell insertion**.
2. **The stage is a measured no-op on the leak-free bench.** With the cell's exact arithmetic replicated
   (`work/dualsync_cell_a511.py`), applied to the 162 dual-mode bench molecules' pop-ordered top-25 lists:
   the 3 ppm gate demotes **384 candidates but changes 0 of 162 lists** (every gate-failing candidate is
   already tail-positioned within ranks 2-25), so 3 / 4 / 4.5 / 5 / 10 ppm produce **byte-identical lists and
   dMRR exactly 0.0000** with degenerate CIs. There is nothing to separate the thresholds on this population.
3. **Power + structure say the true effect is ~0.** Leak-free dual-mode subsets are n = 36 (NOT_TRAIN) and
   n = 15 (CLEAN) — CI widths ±0.03–0.07, an order of magnitude above any plausible threshold effect; and the
   check is formula-level (same formula = same exact mass, spread measured 1e-9 ppm on 25k formulas), while
   the lists are mass-windowed (98 % of candidates within 10 ppm) and 95.6 % of rank-1 errors are
   same-formula — the error class a mass gate cannot see.

## 1. Where the knob lives, and what the stage does

- **Home**: `a511-nist` cell 25 (`# ── Stage 6c: Dual-Mode Consensus Neutral Mass Synchronization (Ranks 2-25,
  Rank-1 Protected) ──`), called with `max_ppm=float(globals().get('DUAL_MODE_MAX_PPM', 3.0))`; the value is
  set in the a511 config cell (`DUAL_MODE_MAX_PPM = 3.0`). Full extracted source:
  `analysis/deepseek/work/dualsync_cell_a511.py`; the prior analysis is `adduct1_notes.md` §1.
- **Effect, exactly**: for molecules with **both** `[M+H]+` and `[M-H]-` spectra:
  `nm_pos = (median(pos precursor) − 1.007276466812) × (1 + 1.5e-6)`, `nm_neg = (median(neg precursor) +
  1.007276466812) × (1 + 1.5e-6)`, `avg_nm = 0.5(nm_pos+nm_neg)`, kept only if the two modes agree within
  25 ppm. Then ranks 2-25 are **stable-partitioned**: candidates whose RDKit `ExactMolWt` is within
  `max_ppm` of `avg_nm` keep their order in front; the rest are appended after (and can be pushed off the
  25). Rank 1 is pinned in code. Fail-open (unparseable candidates keep their place); any exception restores
  `submission_pre_dualsync.csv`.
- **In kz: absent** (see verdict §1). C46's "12-list check" (arms.md §4) showed **0 list differences** on the
  only real lists its author tested, which is why it was never submitted.

## 2. Measurement (leak-free; `analysis/deepseek/dualppm_run.py` → `out_class3/dualppm_run.json`)

Population: the p514_bench/lam_leak bench (1,387 isobench molecules, popularity-ordered top-25 candidate
lists, spectra attached), MSG tags by truth InChIKey-14 (`ext/massspecgym/MassSpecGym.tsv`). Dual-mode
molecules (both modes present, 25 ppm agreement): **162 / 1,387 = 11.7 %** → NOT_TRAIN dual **36**, CLEAN
dual **15**. The stage's partition applied verbatim at 3 / 4 / 4.5 / 5 / 10 ppm; all comparisons molecule-paired
against 3.0 ppm; paired bootstrap 10k, seed 20261201.

| quantity | 3.0 | 4.0 | 4.5 | 5.0 | 10.0 |
|---|---|---|---|---|---|
| demoted candidates (162 molecules) | **384** | 216 | 192 | 168 | 72 |
| **lists changed** | **0** | **0** | **0** | **0** | **0** |
| truth passes gate (ALL dual, n=144 in-window) | 89.3 % | 94.3 % | 95.0 % | 95.7 % | 98.6 % |
| rivals pass gate (n=3,236) | 88.9 % | 94.1 % | 94.8 % | 95.6 % | 98.5 % |
| MRR@25 (ALL / NOT_TRAIN / CLEAN dual) | 0.5684 / 0.5577 / 0.5172 — **identical at every threshold** | | | | |
| ΔMRR vs 3.0 (all subsets) | — | +0.0000 | +0.0000 | +0.0000 | +0.0000 |

Why zero list changes despite 384 demotions — verified with a per-molecule probe: every rival of a molecule
carries the **identical** ppm distance (all same-formula look-alikes share the truth's formula mass; probe
examples: 1.34 / 0.91 / 1.52 ppm for every rival in the molecule). The gate is therefore formula-level, and
the bench lists are ordered with the same-formula block (which passes) in front and the different-formula
entries (which fail) at the tail — i.e. the lists are **already in the partition's output order**, so the
stable partition is a no-op on this bench by construction. The threshold does move the machinery
(384 → 168 demotions from 3 → 5), but none of it lands as a list reordering here, so 3 / 4 / 4.5 / 5 / 10 ppm
are **the same submission** on this population. The two forces a threshold change would trade on a real
interleaved list are both small and opposite: loosening 3 → 5 keeps more wrong-formula rivals in front (bad,
−216 demotions) and demotes fewer truths (truth pass 89.3 % → 95.7 %, good) — by the adduct1 §4 arithmetic
each side is worth ≈ ±0.001-0.002 MRR, far below the 0.008 tie band. The stage's real leverage would be on
lists where wrong-formula candidates sit above right-formula ones inside ranks 2-25 — on the pipeline's own
lists those are ~2 % of positions (mass-windowed retrieval, adduct1_notes §3b), and the author's own 12-list
check already measured **0 differences** there.

## 3. Why this was always going to be flat (the structural record, adduct1_notes.md)

1. Same formula = same exact mass (measured spread 1e-9 ppm over 25,287 multi-structure formulas): the gate
   moves whole formula blocks, never separates isomers — and 95.6 % of rank-1 errors are same-formula.
2. Retrieval is mass-windowed: 98.06 % of list candidates sit within 10 ppm of the truth's mass, so a 3-5 ppm
   post-hoc gate can only reject the ~2 % far-tail — and 90 % of even those are near-isobaric (within 10 ppm).
3. Only 21 % of test molecules (11.7 % of the bench) are dual-mode at all — the stage's coverage is a fifth
   of the file, and the leak-free subsets of that fifth are n = 36 / 15 here.
4. The author's own never-submitted note: the 12-list check found 0 list differences (arms.md §4).

## 4. Decision

- **Keep 3.0 (the shipped default wherever the stage exists); do not spend a slot on C46.**
- On kz specifically there is nothing to tune: the stage is absent, and re-adding it would be a new-cell
  insertion (`a511-nist` cell 25 verbatim, placed before kz's ExtLib apex overlay cell 18) whose measured
  effect on the only leak-free population available is exactly zero list changes. If it is ever built, the
  insertion point and the fail-closed cell are ready in `work/dualsync_cell_a511.py`; the knob would be a
  plain `DUAL_MODE_MAX_PPM = <value>` line at the top of the inserted cell.
- No `old/new` string is issued: the arm is NO-GO and the kz target does not exist.

## 5. Files

- `analysis/deepseek/dualppm_run.py` → `out_class3/dualppm_run.json` (the measurement; the stage's exact
  partition semantics, gate diagnostics, threshold arms, bootstrap).
- `analysis/deepseek/work/dualsync_cell_a511.py` — the extracted Stage-6c cell (verbatim, a511-nist cell 25).
- Prior art reused: `adduct1_notes.md` (mechanism §1, train/test dual-mode statistics §2, structural ceiling
  §3-4), `arms.md` (C46 provenance), `p514_diff.md` (kz cell map).
