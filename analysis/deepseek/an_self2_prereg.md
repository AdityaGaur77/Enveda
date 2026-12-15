# AN-SELF2 pre-registration (written before any arm was scored)

Bench: an_hedge.md instrument B — the 307 v66-SIM molecules in `work/an_hedge_b_warm.json`
(real final-25 list, shipped merged list MRR@25 0.6920, base rank-1 exact 174/307 = 0.567).
The 348 SIM truths are all distinct molecules (checked: 348 unique InChIKey-14, 0 duplicate
truths), so a pseudo label can only equal the target's truth when one query's *wrong* rank-1
happens to be another query's answer. Strict (drop those) vs allow is still reported.

Question: does the an_self pseudo-anchor loop become useful when the label supply is the SIM
pipeline's rank-1 (0.567 exact) instead of the v66 tier model's rank-1 (0.02 exact)?

## Defaults rejected before design

1. **Pseudo label = the analogue vote's own top-1 / any model output the cell already makes.**
   This is the obvious self-training move and it is what an_self measured (0.02 label precision
   on the tier base). Here a better label exists for a project-specific reason: the shipped
   SIM rank-1 is exact on 174/307 (0.567), 28x the an_self base. Task fixes this label anyway.
2. **Confidence = the target's own list margin (a `gap_z`/fused-score top-decile gate).** The
   standard "confident prediction" gate. Rejected as the *only* gate: it scores the target's
   prediction, not the correctness of the *neighbour's* label that becomes the anchor. A
   neighbour-specific signal is available (the neighbour's own base margin / anchor cosine) and
   a relational signal is available (Tanimoto between the target's rank-1 and the label). All
   three families are measured, with the threshold fitted on one half only.
3. **Just concatenate pseudo anchors and score with the shipped `max`.** The default engineering
   move. It silently changes two things at once (label source and aggregation), so the an_self
   secondary result (sum beats max) is re-measured here separately: train-only `max` vs
   train-only `sum`, and every pseudo arm under both.

Also rejected: a structure-kNN pool of all 307 rank-1 structures (drops the spectrum, which is
the only thing the cell actually has); in-sample threshold scanning (an_hedge showed it burns
the half); and any gate that reads a truth key.

## Protocol

- Split: md5(key) parity, identical to an_hedge (140 fit / 167 test among the 307).
- Pseudo edges: modified cosine over the 307 SIM query spectra (notebook `build_spectra` /
  `modified_cosine`, same adduct, >= 6 matched peaks, best over shared adducts). Weight = cos^4.
- Anchor set = the 5 deployed train anchors (`an_slots_nb_warm.parquet`) + up to 5 pseudo anchors
  whose label is the neighbour's shipped rank-1 structure. Strength gate tau_nb in {0.5,0.6,0.7}.
  Never the query itself.
- Arms: aggregation in {max, sum}; label rule in {allow, strict}; gate in
  {none,
   agree >= a for a in {0.3,0.4,0.5,0.6},        # tan(target base rank-1, pseudo label)
   nb_margin >= fit-quantile q for q in {0.5,0.7,0.9},  # neighbour's base fused-score margin
   nb_top1cos >= a for a in {0.6,0.7,0.8},       # neighbour's strongest train-anchor cosine
   t_margin >= fit-quantile q for q in {0.5,0.7,0.9}}   # target's own base margin
  (all thresholds derived on the fit half only; edge gates are AND-ed with tau_nb).
- Selection: best fit-half MRR@25; ties to fewer fired queries, then higher tau_nb, then no gate.
- Report: frozen test half + full bench, paired bootstrap 95% CI (4000 draws).
- Extra controls: train-only max vs sum; pseudo-only; oracle labels (neighbour's *true* structure)
  as the channel upper bound; label precision vs edge cosine and gate signals, fit half only.

## What would count as GO

Frozen-gate test-half Delta MRR@25 vs shipped analog with a paired 95% CI excluding 0, and the
full-bench CI in the same direction. Anything else is NO-GO. Because the shipped merge always
inserts 5 candidates at ranks 2,4,6,8,10, a non-truth insertion cannot change the truth's rank;
the only positive channel is a metric twin of the truth entering an earlier slot than the base
truth. That arithmetic is stated up front, not discovered after.
