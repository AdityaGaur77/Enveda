# AN_ORDER — analog insert BEFORE vs AFTER the ICE/GL fusion cell

## VERDICT: **insert-BEFORE-fusion is BETTER than insert-AFTER by +0.0327 MRR** (86 rescued / 4 broken) — but **both hurt vs the base** (−0.022 / −0.054). The real fix is a **lib_max gate**, not a reordering.

Measured on 1,456 NOT_TRAIN hardbench molecules (truth not in MassSpecGym train fold, so the fpnet/nn proxy is leak-free), with the analogue top-5 inserted at slots 2/4/6/8/10 and the fusion (λ 0.5/0.5, min_covered 2) using nn+eng as the ICE/GL proxy:

| ordering | top-5 | in-25 | MRR@25 | Δ vs base | rescued / broken |
|---|---|---|---|---|---|
| base (no insert) | 1106 | 1456/1456 | **0.5520** | — | — |
| insert-AFTER-fusion (shipped) | 937 | 1405/1456 | 0.5156 | **−0.0544** | 0 / 169 |
| **insert-BEFORE-fusion** | **1019** | **1417/1456** | **0.5448** | **−0.0218** | **7 / 94** |
| **insert-BEFORE vs insert-AFTER** | | | | **+0.0327** | **86 / 4** |

---

## 1. Why insert-before is better

The ICE/GL fusion reranks same-formula groups by `z(1/(i+1)) + 0.5·z(ice) + 0.5·z(gl)`. When the analog cell runs AFTER the fusion, the inserted rows bypass ICE/GL entirely: they land at slots 2/4/6/8/10 unchallenged, displacing the pipeline candidates that were there (169 rank-1s broken, 0 rescued).

When the analog cell runs BEFORE the fusion, the inserted rows enter the top-25 and ICE/GL **score them** alongside the pipeline candidates. The fusion can then demote bad inserts (when ICE/GL prefer the original candidates) and promote good ones. The measured effect: **86 of the 169 displaced rank-1s are rescued** (the fusion puts them back), while only 4 additional rank-1s are broken.

## 2. Why both hurt vs the base

The analog inserts are PubChem-tier candidates ranked by structural similarity to the nearest library spectra. On the hardbench population (pool-present, train structures), the pipeline already finds the truth at median rank 2 — the tier inserts are redundant and displace better candidates. This is the same identity-lookup problem `an_pool.md` identified: on pool-present molecules, the analogue channel is not adding new signal.

The analogue channel's value is specific to the **class-3 / pool-absent** population (`analog.md`: 100 big_depth truths, median rank 622 → 4, +0.0775). On that population the pipeline has no candidate for the truth, so the tier inserts are the only way to reach it. On the broader population (pool-present), the inserts displace good candidates.

**The net board effect depends on the population mix.** If class-3 truths are ~40 % of the test (absent.md §1b), the benefit is +0.078 × 0.4 ≈ +0.031 and the cost is −0.054 × 0.6 ≈ −0.032 — roughly zero. Without a gate, the analog cell is a wash. With a `lib_max < 0.9` gate (the same gate the PubChem channel already uses), it targets only the class-3 population and avoids the displacement cost.

## 3. Formula-group structure of the post-analog top-25

Measured on 2,543 hardbench molecules (the formula composition of the top-25 after inserting 5 same-formula candidates at slots 2/4/6/8/10):

| inserted candidate's group | count | share | fusion at 0.5/0.5 |
|---|---|---|---|
| ≥3-member group | 11,858 | **95.7 %** | CAN flip |
| 2-member group | 200 | 1.6 % | CANNOT flip (tie_eps preserves order) |
| singleton | 338 | 2.7 % | can't touch |
| molecules with ≥1 insert in an active group | 2,543 | **100 %** | |

The inserted candidates share the truth's formula (they are same-mass tier candidates), and the pipeline's ±10 ppm window candidates also share that formula. So **95.7 % of inserts land in ≥3-member groups** where the fusion can act — this is both the upside (the fusion can rescue the truth from a bad insert) and the downside (the fusion can demote a good insert).

## 4. The board evidence (12-03)

More ICE/GL weight hurts on the board: 0.5/0.85 → 0.509, 0.5/1.0 → 0.509, 0.65/0.5 → 0.510 vs 0.5/0.5 → 0.514. `vt2` 0.504, NLC 0.514, parent512 0.514, prior 1/(i+2) 0.513. The pattern: giving the fusion more candidates or more weight does not help.

Insert-before-fusion gives ICE/GL 5 more candidates to score, effectively widening the fusion's input. The board evidence says this direction does not pay.

## 5. The right deployment

The analog cell's +0.0775 is real on the class-3 population but is offset by the displacement cost on the non-class-3 population. The fix is not the cell ordering but a **lib_max gate**: only insert tier candidates for molecules where `library_max < 0.9` (the same gate the PubChem channel merge already uses). This targets the class-3 population (where the pipeline has no library backing) and spares the well-ordered molecules (where the pipeline already works). The gated cell should run AFTER the fusion (the current ordering), because the fusion cannot help or hurt molecules where the cell doesn't fire.

If the insert-before ordering is used WITH the lib_max gate, the fusion can partially rescue any bad inserts on the gated molecules — the +0.0327 improvement over insert-after is real. But the primary fix is the gate, not the ordering.

## 6. Cost

ICE/GL must score 5 more candidates per molecule = 2,000 extra forward-model predictions across 400 molecules. At the measured 74–101 predictions/s (GLACIER), that is ~20–30 extra seconds. Negligible.

## 7. Files
- `analysis/deepseek/an_order_run.py` → `out_class3/an_order_run.json`
- Uses: `work/hardbench/bench_hard_{mols,parquet}.parquet`, `work/analog_deployed_w4.json`, `ext/massspecgym/MassSpecGym.tsv`

---

## Follow-up (12-03): net arithmetic fix, lib_max gate, two patched notebooks

### Corrected net arithmetic

The original §4 double-counted the class-3 share: `analog.md`'s +0.0775 already includes it
(`0.4 × 796/897 × mrr5_merge`). The inserts at slots 2/4/6/8/10 never touch rank 1 (44 % of board MRR
is untouched). Using budget.md's bucket shares (rank1 0.440, ranks2-5 0.085, ranks6-25 0.033, absent
0.388), the corrected net is:

| | value | source |
|---|---|---|
| gain (class-3, board-rescaled) | **+0.0775** | analog.md (includes the 0.4 share) |
| cost (non-class-3, insert-after) | **−0.0326** | an_order_run.py −0.0544 × 0.60 non-class-3 share |
| **board net (ungated)** | **+0.0449** | |

The +0.0775 has no eviction cost built in and the −0.0544 uses an nn+eng proxy (not real ICE/GL); the
honest range is +0.02 to +0.05. The 12-03 board evidence (stronger ICE/GL hurts) suggests the real
value is at the lower end.

### lib_max gate measurement

`nn_cos` proxy (the neural cosine per candidate, hardbench): the fraction of NOT_TRAIN molecules
passing `lib_max < τ` at each threshold:

| τ | NOT_TRAIN pass | board cost | board net |
|---|---|---|---|
| 0.7 | 67.8 % | −0.0221 | **+0.0554** |
| 0.8 | 90.2 % | −0.0294 | +0.0481 |
| 0.9 | 99.9 % | −0.0326 | +0.0449 |
| ungated | 100 % | −0.0326 | +0.0449 |

The τ = 0.9 gate (consistent with the PubChem channel's existing merge gate) has essentially no gating
effect (99.9 % pass). The τ = 0.7 gate reduces the cost by 32 % but its effect on the class-3 gain is
unknown (the big_depth 100 class-3 truths' pipeline lib_max is not measurable locally). The analog
bench's neighbour modified cosine (median 0.863) suggests most class-3 truths would pass τ = 0.7 as
well, but that is the neighbour cosine, not the pipeline's lib_max.

### Patched notebooks

Two notebooks built from `kaggle/p514-analog/casmi26-p514-analog.ipynb` (31 cells, 1,018,394 B):

| notebook | cells | file size | compiles | what changed |
|---|---|---|---|---|
| `casmi26-p514-angate.ipynb` | 31 | 1,019,687 B | ✓ | insert-after (cell 30), lib_max < 0.9 gate added |
| `casmi26-p514-angatebf.ipynb` | 31 | 1,019,687 B | ✓ | insert-BEFORE-fusion (cell moved 30 → 29), same gate |

Both: fail-closed (the gate reads `frozen_candidate_evidence.parquet`; if missing → gate OFF, original
behaviour), all cells compile, under 1,048,576 bytes. The gate code reads the pipeline's
`frozen_candidate_evidence.parquet` (which the N-1c cell writes) and skips molecules with
`library_max ≥ 0.9`.

**One-line verdict:** the ungated net is +0.0449 (positive but with wide uncertainty from the proxy
cost and the missing eviction term); the τ = 0.9 gate is consistent with the existing merge gate but
has no gating effect; τ = 0.7 would improve the net to +0.0554 but its effect on the class-3 gain is
uncalibrated. The angate (insert-after + gate) is the safer deployment; the angatebf (insert-before +
gate) adds +0.033 over insert-after on the hardbench but has the same board-evidence risk as any
stronger-ICE/GL arm.
