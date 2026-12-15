# AN-SELF2 — pseudo-labelled test-to-test anchors on the v66-SIM bench

**NO-GO.** Adding pseudo anchors built from other bench queries' shipped rank-1 changes the truth
rank of **0 of 307 queries** relative to the same-aggregation train-only arm, in every one of the
168 `train+pseudo` arms, under both `max` and `sum`, every tau, every label rule and every gate.
Replacing those pseudo labels with the neighbours' **true** structures (oracle) also changes 0
rows, and the 12 source-only pseudo arms are rank-identical to the 12 source-only oracle arms. The
measured ceiling of test-to-test information on this bench is exactly zero, so the verdict does not
depend on label quality, threshold, or gate.

## Defaults rejected

1. **Score all 272 arms on the whole bench and keep the best.** The best source-only arms
   (`pseudo|max|t0.70`, and its oracle twin) move 103 rows and gain +0.048 MRR@25, which is exactly
   the kind of number that gets shipped by accident. Rejected: md5(key) parity split (140 fit /
   167 test, the same split as `an_hedge.md`), select on fit, freeze on test.
2. **Tune the similarity threshold on the result.** Rejected: tau is fixed at {0.5, 0.6, 0.7} and
   every gate threshold is a fit-half quantile of a signal computed without truth. No threshold
   was moved after seeing a test number.
3. **Just concatenate pseudo anchors and keep the shipped `max`.** This is the obvious engineering
   move and it is silently a no-op here: with `max`, a train anchor that wins for a candidate keeps
   winning after pseudo anchors are appended, so the inserted top-5 can only change if a pseudo
   anchor out-scores all five train anchors for some candidate. It does for a handful of rows
   (21/184 candidate sets change) and for **zero** truth ranks. `sum` was run as the task asks and
   is the only aggregation that moves anything, for reasons unrelated to pseudo labels (below).
4. **Believe the source-only arms.** `pseudo|...` and `oracle|...` score 0.7401 vs 0.6920 shipped.
   Rejected as evidence: on the 48 queries where a pseudo edge actually fires at tau=0.7 they get
   0 wins and 1 loss; the gain is entirely queries with no admissible edge, where nothing is
   inserted and the truth reverts from its shifted rank to its base rank. The all-rows no-insert
   reference is 0.7534, so even that arm is worse than doing nothing.

Also rejected up front: a structure-kNN pool of the 307 rank-1 structures (drops the spectrum, the
only signal the cell has), and any gate that reads a truth key.

## What was run

- Bench: the 307 v66-SIM molecules in `work/an_hedge_b_warm.json`, real final-25 lists, shipped
  merged MRR@25 0.6920, base rank-1 exact 174/307 = 0.5668.
- Pseudo graph: `modified_cosine` over the 307 SIM spectra, same adduct, >=6 matched peaks, best
  over shared adducts; 36,451 scored pairs, 323 undirected edges >=0.5 (646 directed, 184 targets),
  88 >=0.6 (176 directed, 91 targets), 33 >=0.7 (66 directed, 48 targets), max cosine 0.9704.
- Anchor set: the 5 deployed train anchors (`an_slots_nb_warm.parquet`) + up to 5 pseudo anchors
  (neighbour's shipped rank-1, weight cos^4, strongest edges first). Never the query itself.
- 272 arms: 2 `train` + 168 `train+pseudo` + 12 `pseudo` + 84 `train+oracle` + 6 `oracle`; all
  gate thresholds from the fit half only. 307 x 272 truth ranks in `work/an_self2/ranks.parquet`.
- Baseline check: the shipped config reproduces all 307 dump truth ranks exactly and MRR@25
  0.6919987008097505.

## Result 1 — the pseudo channel is empty

| comparison (all 307 rows) | arms | rows whose truth rank differs |
|---|---|---|
| `train+pseudo` vs same-agg `train`, every tau/label/gate | 168 | **0** |
| `train+oracle` vs same-agg `train`, every gate | 84 | **0** |
| `pseudo` vs `oracle` (all 12 source-only pairs) | 12 | identical in 12/12 |

The last row is the important one: swapping a noisy label for the neighbour's exact ground-truth
structure produces the *same* ranks. On this bench the edges carry no exploitable information at
any label quality.

## Result 2 — the fitted arm, frozen

Fit-half argmax is a tie at 0.65606 among many arms (the fit half contains 1 of the 2 rows that
the `sum` change moves). The pre-registered tie-break (fewer fired, then higher tau) picks
`train+pseudo|sum|allow|t0.70|t_margin0.90`, whose gate fires on **0/140 fit** and 2/167 test
queries. Its ranks are identical to `train|sum|allow|t0.00|none0.00` on **307/307** rows, so the
frozen number below is a sum-aggregation result, not a pseudo-label result.

| arm (frozen) | test MRR@25 | shipped | delta | paired 95% CI | W/L |
|---|---|---|---|---|---|
| fit pick (= `train|sum`) | 0.726618 | 0.725121 | +0.00150 | [0.00000, 0.00449] | 1 / 0 |
| `train+pseudo|max|allow|t0.60|none` | 0.725121 | 0.725121 | 0.00000 | [0.00000, 0.00000] | 0 / 0 |

The pre-registered GO rule was: test-half CI excluding 0 **and** full-bench CI in the same
direction. The lower bound is exactly 0 (only 1 of the 167 paired test differences is non-zero),
so the rule fails, and the surviving delta belongs to `sum`, not to pseudo anchors.

## Result 3 — sum vs max on this bench

| split | n | MRR@25 max | MRR@25 sum | delta | paired 95% CI |
|---|---|---|---|---|---|
| fit | 140 | 0.652488 | 0.656060 | +0.00357 | [0.00000, 0.01071] |
| test | 167 | 0.725121 | 0.726618 | +0.00150 | [0.00000, 0.00449] |
| full | 307 | 0.691999 | 0.694442 | +0.00244 | [0.00000, 0.00651] |

MRR@5 deltas are identical (no changed row crosses rank 5 or 25). Two rows change, both win, and
both are the tier-twin mechanism `an_slots.md` describes:

| key | base truth rank | shipped rank | sum rank | what `sum` inserted at slot 2 | delta |
|---|---|---|---|---|---|
| `m_s5d7b2` | 3 | 4 | 2 | a different SMILES with the truth's InChIKey-14 | +0.25 |
| `m_sf133d` | 0 (truth absent) | 0 | 2 | a different SMILES with the truth's InChIKey-14 | +0.50 |

Full-bench gain is therefore 0.75/307 = 0.00244. `sum` changes which twin lands in slot 2; the
pseudo anchors contribute nothing on top (`train+pseudo|sum` is rank-identical to `train|sum` for
all 307 rows and all 84 sum configs). This is a real, deployable one-line change, but it is
orthogonal to this task and rests on 2 rows with a CI that includes 0. It is not part of the
verdict.

## Result 4 — label precision does not improve with spectral cosine

Fit half only (208 directed edges >= 0.5), truth used for audit only. "Correct for its source
query" means the neighbour's shipped rank-1 is the neighbour's own answer.

| edge cosine | edges | label correct for its source query | label == target's truth |
|---|---|---|---|
| 0.5–0.6 | 138 | 0.572 | 0 |
| 0.6–0.7 | 47 | 0.426 | 0 |
| 0.7–1.0 | 23 | 0.435 | 0 |
| all >= 0.5 | 208 | 0.524 | 0 |

Precision is flat, even falling, in cosine. That is why no gate family helps: the `agree`,
`nb_margin`, `nb_top1cos` and `t_margin` gates only remove edges (at tau=0.6, from 91 fired with
no gate down to 10 at `agree>=0.6`) and leave every arm's ranks unchanged. Edges whose label
equals their target's own truth do not change any rank either: all 90 strict/allow pairs are
rank-identical (dropping those edges changes no inserted top-5).

Note the 348 SIM truths are all distinct InChIKey-14 (0 duplicate molecules), so there is no
duplicate-test-molecule inflation to allow or forbid here; the strict/allow distinction is vacuous
by data, not by choice.

## Why the ceiling is structural, not a tuning failure

- 306 of 307 base lists already contain the truth. The shipped merge inserts 5 candidates at
  output ranks 2,4,6,8,10, so a non-truth insertion can only push the truth down. The only
  positive channel is an exact metric twin of the truth entering an earlier slot than the base
  truth, which is an accident of the fingerprint, not information from the neighbour.
- The all-rows no-insert reference scores **0.7534**, i.e. the shipped merge costs 0.0614 on this
  bench. Every arm that inserts 5 candidates is bounded below that, whatever the anchors.
- 28 of the 184 edged queries have a metric twin of the truth somewhere in the candidate window,
  and 15 of those have the truth at base rank 2 or worse (or absent), where an earlier slot can
  help. The train anchors already exploit 6 of them (the known twin promotions in `an_slots.md`).
  Pseudo and oracle anchors add no new helpful twin: the ranks of all 6 are unchanged and no other
  row moves. The only extra promotion on the bench comes from `sum` reordering train-anchor scores,
  not from a new label (`m_s5d7b2`, `m_sf133d`).
- `an_self.md` saw oracle gain +0.055 on the cold bench because the truth was **not** in the list.
  That channel is closed here by construction (1/307 absent). This bench measures displacement
  only, so it can reject a change but cannot validate one.

## If this had been GO

No cell is produced. A test-to-test anchor cell is not fail-closed by construction: it needs every
test query's rank-1 before it can score any single query. It would have to run in two phases —
phase 1 score the whole test set with the shipped cell and persist the rank-1 structures plus the
spectra graph, phase 2 re-score with the pseudo anchors — and fail closed if phase 1 is incomplete
or fewer than N admissible edges exist. The measured ceiling here (zero, with oracle labels) gives
no reason to pay that deployment cost.

## Reproduce

```
py -3.14 -X utf8 analysis/deepseek/an_self2_graph.py          # edges
py -3.14 -X utf8 analysis/deepseek/an_self2_score.py --workers 8   # 307 x 272 ranks, 1336 s
py -3.14 -X utf8 analysis/deepseek/an_self2_eval.py           # fit selection, deltas, CIs
py -3.14 -X utf8 analysis/deepseek/an_self2_mech.py --workers 8    # inserted-set / twin audit
py -3.14 -X utf8 analysis/deepseek/an_self2_close.py          # equality + decomposition checks
py -3.14 -X utf8 analysis/deepseek/an_self2_why.py            # the two rows sum changes
```

Outputs under `analysis/deepseek/work/an_self2/`: `ranks.parquet`, `configs.parquet`,
`meta.parquet`, `pairs.parquet`, `score_info.parquet`, `mechanism.parquet`, `eval.json`,
`eval.log`.
