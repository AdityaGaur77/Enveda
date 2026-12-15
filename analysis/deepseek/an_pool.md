# AN_POOL — analogue voting over the pool window and the VT tier

## VERDICT: **NO-GO** — analogue voting on the pool HURTS badly (and the VT is unmeasurable)

Measured on the hardbench 1,058 dual-mode molecules (pool-present, truth in the 60-cap, both [M+H]+ and
[M-H]- spectra), with the truth's own library entry excluded to simulate the hidden test:

| metric | base (frag_def) | analogue re-order |
|---|---|---|
| median truth rank | **2** | **12** |
| top-5 | **743/964 (77 %)** | **326/964 (34 %)** |
| MRR@25 | **0.5869** | **0.2288** |
| rescued / broken | — | **48 / 465** |

The analogue voting **destroys** a well-ordered list. The reasons are structural and unavoidable:

1. **The truth is already at rank 1-3** in the pool window under the shipped frag_def ordering (median 2).
   There is almost no headroom for improvement — and enormous room for disruption.
2. **The identity-lookup exclusion removes the strongest vote for the truth.** These are train structures
   whose own spectrum is in the library. Excluding the truth's entry (to simulate the hidden test) leaves
   only weaker analogues, which are shared across the pool window's same-formula candidates. The truth
   loses its cos⁴ = 1.0 vote and drops.
3. **The pool window is tiny (median ~40-60 rows)** — the same-formula isomers of the truth dominate it,
   and the analogue score (Tanimoto to library neighbours) cannot separate isomers (the measured spread
   within a formula is 1e-9 ppm). The analogue voting reshuffles isomers randomly.

## 1. Why the pool is different from the PubChem tier

The analogue channel worked on the PubChem tier (`analog.md`: median 622 → 4, +0.0775) because:
- The tier is **14k rows** with a weak prior (popularity at median 3,297). The analogue voting replaced
  a bad ordering with a good one.
- The truths are **pool-absent** class-3 structures: their own spectrum is NOT in the library, so the
  5 nearest neighbours are genuine analogues (not self-hits), and the channel is a genuine close-analogue
  detector.

The pool window is the opposite on both counts:
- **58 rows** with a strong prior (frag_def at median truth rank 2). There is nothing to fix.
- The truths are **pool-present** train structures whose spectra ARE in the library. Excluding the truth's
  own entry (the correct hidden-test simulation) removes the dominant vote and promotes whatever is
  structurally closest to the remaining analogues — which are the wrong isomers.

## 2. VT analogue voting — unmeasurable

The VT channel's top-50 rows per molecule exist only in Kaggle run outputs (`vt_lists.json` for the 12
visible smoke molecules). The hidden-test VT rows are computed at inference time inside the notebook's
VT cell. There is no local dataset of VT rows for any bench population.

Even if VT rows were available, the structural argument applies: the VT rows are one-step derivatives of
pool candidates, the analogue score is formula-level (isomers share it), and the VT channel already has
its own scoring mechanism (f.z + priors + NEURAL rerank). The pool result (465 broken / 48 rescued)
bounds the expected effect.

## 3. Overlap with the PubChem tier channel

The PubChem tier analogue channel (analog.md) found 59/100 truths in its top-5. Those truths are
pool-ABSENT (they are class-3 structures not in the 710k pool). The pool analogue channel operates on
pool-PRESENT truths — a completely different candidate population. There is no overlap to measure: the
two channels address disjoint sets of truths.

## 4. Numbers

`an_pool_run.py` → `out_class3/an_pool_run.json`. The script:
1. Loads hardbench (2,932 mols, 123k candidate rows with SMILES, 42k spectra).
2. Builds a mini-library from the hardbench molecules' own [M+H]+ spectra (20,970 spectra, 2,499 keys).
3. For each of the 1,058 dual-mode molecules: finds the 5 nearest library spectra by modified cosine
   (excluding the truth's own key), scores each of the 60 pool-window candidates by
   `max_j cos_j⁴ · Tanimoto(candidate, neighbour_j)`, stable-partitions ranks 2-25 by the analogue score.
4. Measures truth rank before (frag_def) and after (analogue).

## 5. Decision

**NO-GO for both the pool and the VT extension.** The analogue channel's value is specific to the
PubChem tier's weak-prior/large-window/absent-truth regime. The pool's strong-prior/small-window/
present-truth regime is the opposite, and the measurement confirms the channel hurts there. The right
action is the `analog.md` patch on the PubChem tier alone (already built and local-tested).
