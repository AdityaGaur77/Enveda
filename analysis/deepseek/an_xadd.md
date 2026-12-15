# AN_XADD — anchors from other ion forms

**Verdict: NO-GO.** Same-polarity cross-adduct retrieval adds **5 / 12 / 13** selected anchors in the
warm / cold / colder libraries and increases anchor coverage by **0 / 2 / 1** queries. It produces
**zero extra direct truth insertions** in any arm. For the unrestricted `all` arm, exact shipped-list
MRR@25 is unchanged warm and colder and changes by **−0.00100** cold (paired 95 % CI
**−0.00300 … 0**). The other-form-only `orphan` arm has exactly zero rank effect everywhere. Cold
anchor coverage improves 68 → 70, but correct top-25 coverage does not: one truth leaves the top 25
and none enters. There is no deployment patch.

## Defaults rejected

- **Just add every adduct to `_NNET_ADDUCTS`.** The shipped retrieval compares equal adduct labels;
  this is the already-measured `an_var.md` `[M+Na]+` arm and never matches a protonated query to a
  sodiated library spectrum.
- **Neutralise precursor masses and pool all same-polarity spectra.** That erases the ion-form-pair
  diagnostics and treats water-loss/formate spectra as interchangeable with native spectra. The
  question here is which otherwise unused structures become anchors, so those distinctions must stay.
- **Fit a weight per adduct pair on the 100 bench truths.** The selected pair cells contain only 1–8
  anchors, and there is no positive rank signal to validate a fit against. Such a fit would be sparse,
  post-hoc bench tuning rather than independent evidence.

## 1. Primary result: exact emitted-list MRR@25

The baseline is the native-anchor shipped analogue, not the model-only list. Both arms replace only
the anchor retrieval; the model top-25, `cos**4` vote, five new structures, and insertion positions
2/4/6/8/10 stay fixed. MRR@25 is `mean(1/r)` when the truth is in the emitted 25-list and zero
otherwise. A query without anchors is a no-op. Intervals are 10,000-draw paired percentile bootstraps
over the same 100 queries, seed 20261203.

| scenario | arm | native → arm MRR@25 | Δ vs native | paired 95 % CI | RR gain / harm | direct truth insertions native → arm |
|---|---|---:|---:|---:|---:|---:|
| warm | `all` | 0.22899 → 0.22899 | **0** | 0 … 0 | 0 / 0 | 55 → 55 |
| warm | `orphan` | 0.22899 → 0.22899 | **0** | 0 … 0 | 0 / 0 | 55 → 55 |
| cold: no `enveda-180` | `all` | 0.09282 → 0.09182 | **−0.00100** | **−0.00300 … 0** | 0 / 1 | 18 → 17 |
| cold | `orphan` | 0.09282 → 0.09282 | **0** | 0 … 0 | 0 / 0 | 18 → 18 |
| colder: also no `pluskal_ms2` | `all` | 0.05321 → 0.05321 | **0** | 0 … 0 | 0 / 0 | 5 → 5 |
| colder | `orphan` | 0.05321 → 0.05321 | **0** | 0 … 0 | 0 / 0 | 5 → 5 |

A zero interval here denotes exactly zero per-query rank movement on this bench; it is not a claim
that the population effect is known to be exactly zero. The cold interval is one-sided because the
only rank movement is harmful.

The analogue-order diagnostic agrees, so insertion arithmetic is not hiding a gain. For `all`, its
MRR@25 delta is 0 warm, **−0.000179** cold (95 % CI −0.000536 … 0), and 0 colder. Every corresponding
`orphan` delta is 0 with a 0 … 0 interval.

For reference, the model-only MRR@25 is 0.03016. The native warm arm's exact `mrr5` is **0.10667**,
exactly reproducing the shipped arm in `an_var.md`; the MRR@25 numbers above are the requested metric,
not a conversion of the earlier `mrr5` or headline-gain convention.

## 2. Extra anchors and cold coverage

`Extra pairs` means new leak-free `(query, library InChIKey-14)` anchors relative to native. It is not
the net row count: a cross-adduct anchor can displace a native anchor under the same top-five cap.
Raw cross edges are the pairs passing cosine ≥ 0.6 and ≥ 6 matches before leak exclusion and the cap.

| scenario | valid other-form-only library structures | raw cross edges | selected cross anchors (queries) | extra pairs | displaced native | total anchors native → `all` | queries with anchors native → `all` | emitted lists changed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| warm | 7,932 | 255 | 5 (4) | 5 | 5 | 426 → 426 | 89 → 89 | 2 |
| cold | 5,295 | 66 | 12 (8) | 12 | 5 | 226 → 233 | **68 → 70** | 4 |
| colder | 5,569 | 42 | 13 (8) | 13 | 3 | 149 → 159 | **50 → 51** | 2 |

Only **2 / 1 / 3** of the selected warm / cold / colder cross anchors are genuinely other-form-only
structures. Restricting retrieval to that mechanism gives the `orphan` result:

| scenario | orphan cross anchors | extra pairs | displaced native | total anchors native → orphan | coverage native → orphan | emitted lists changed |
|---|---:|---:|---:|---:|---:|---:|
| warm | 2 | 2 | 2 | 426 → 426 | 89 → 89 | 1 |
| cold | 1 | 1 | 1 | 226 → 226 | 68 → 68 | 1 |
| colder | 3 | 3 | 2 | 149 → 150 | 50 → 50 | 1 |

Thus the two extra cold queries and one extra colder query in `all` are **not** examples of the clean
“molecule exists only under another ion form” mechanism. Their selected cross anchors also have a
native-form consensus somewhere in the library; cross-adduct matching retrieved a structure that the
native comparison did not. The strict orphan mechanism adds no query coverage in any scenario.

Selected `all` anchors by directed pair show why a fitted pair-weight table is not supportable:

| query → library ion form | warm | cold | colder |
|---|---:|---:|---:|
| `[M+H]+ → [M+NH4]+` | 2 | 1 | 1 |
| `[M+H]+ → [M+Na]+` | 1 | 0 | 1 |
| `[M+H]+ → [M+K]+` | 1 | 0 | 0 |
| `[M+H]+ → [M-H2O+H]+` | 1 | 6 | 8 |
| `[M+H]+ → [M-2H2O+H]+` | 0 | 4 | 2 |
| `[M-H]- → [M+CH2O2-H]-` | 0 | 1 | 1 |
| `[M-H]- → [M-H2O-H]-` or `[M+Cl]-` | 0 | 0 | 0 |

## 3. Extra correct votes: intermediate score versus emitted list

“Truth vote” is the shipped score evaluated at the truth:
`max_j modified_cosine_j**4 × Tanimoto(truth, anchor_j)`. This distinguishes a larger intermediate
vote from a correct structure actually reaching the 25-list.

| scenario | arm | queries with truth-vote increase | Σ truth-vote delta | extra direct truth insertions | truth enters / leaves exact top 25 |
|---|---|---:|---:|---:|---:|
| warm | `all` | 0 | 0 | **0** | 0 / 0 |
| warm | `orphan` | 0 | 0 | **0** | 0 / 0 |
| cold | `all` | 3 | +0.04154 | **0** | 0 / 1 |
| cold | `orphan` | 1 | +0.00588 | **0** | 0 / 0 |
| colder | `all` | 2 | +0.03100 | **0** | 0 / 0 |
| colder | `orphan` | 1 | +0.00835 | **0** | 0 / 0 |

The two newly covered cold queries are `BDYGBSDHVZVLKO` and `MKNZNBNYAQMRNP`. Their truth votes rise
from zero to 0.02265 and 0.01300, respectively, but neither truth reaches the analogue insertion five
or the model top 25. The other cold vote increase is `PJOYBTJEALXZFJ` (0.02797 → 0.03385), also still
outside the emitted list. Colder repeats the same pattern: larger votes, no correct insertion.

The single cold harm is `RNJJMPDJPFUGMY`. A `[M+H]+ → [M-2H2O+H]+` anchor (`WVVUGOCPOVLEAI`,
cosine 0.796802) promotes `XSTJYTJMRRBBJC` into the insertion five. The truth moves from fifth new
structure, output rank 10, to sixth and is not inserted. Its own best vote remains 0.141388 from the
native `[M-H]-` anchor `FMXGFSMRUMHZLD`. This is a top-five displacement cost, not a noisy confidence
interval around a rescue.

## 4. What was tested

The bench is the frozen 100-molecule `big_depth` set: held-out sanpier-validation timsTOF class-3
truths, ±10 ppm PubChem windows, and the same v66 model lists used by `an_cold.md` / `an_var.md`.
The query representation remains the shipped `[M+H]+` / `[M-H]-` consensus; adding new query ion forms
would confound library-anchor recovery with a query-side change.

The library adds only monomer forms in `analysis/adduct_recover.py`:

- positive: `[M+H]+`, `[M+NH4]+`, `[M+Na]+`, `[M+K]+`, `[M-H2O+H]+`, `[M-2H2O+H]+`;
- negative: `[M-H]-`, `[M+CH2O2-H]-`, `[M+Cl]-`, `[M-H2O-H]-`.

Every native query adduct is compared with every supported library adduct of the same polarity.
Polarity follows the ion-form suffix, avoiding the few inconsistent `ionization_mode` labels. Dimers,
multiply charged forms, radicals, and transformations outside the supplied shift table are not added.
The baseline notebook's sparse prefilter and exact modified cosine are reused. Its direct-fragment
alignment is unchanged; its neutral-loss alignment uses `query_precursor − library_precursor`, which
contains both the analogue neutral-mass difference and the adduct shift. No cross-mode concordance or
rank-1 candidate scorer from `big_isomer.md` §4 is recomputed.

The three pre-registered lists are:

1. `native`: same-adduct retrieval, exactly the shipped baseline;
2. `all`: best same- or cross-adduct edge per library structure, followed by the shipped top-five and
   `cos**4` structural vote;
3. `orphan`: `all`, except a cross edge is allowed only if that structure has no valid native-form
   consensus anywhere in the library. This directly tests the proposed otherwise-unused-structure
   mechanism without a bench-fitted weight.

### Three-check audit of the design choices

| choice | could it be a generic answer? / is it the first default? | why it fits this project |
|---|---|---|
| Directed native-query × supported-library pairs | Pooling is the usual first move; the fixed query side and directed pair ledger are specific to this baseline | `an_var.md` already showed that adding equal-label Na spectra does nothing, while this task asks only for unused **library** anchors |
| Keep modified cosine, including precursor-shifted losses | This is the standard choice, explicitly forced by the task and shipped cell | It preserves baseline arithmetic, and a synthetic sodiated spectrum shifted by 21.981941534 Da is recovered with six matches and cosine 1.0 |
| Separate `orphan` from `all` | This is not a generic scoring arm | It uses this library's native-form availability to distinguish new-molecule coverage from replacement of an existing native anchor |
| Exact 25-list paired MRR@25; no pair-weight fit | The metric is required; refusing a sparse bench fit is forced by the observed pair counts | The largest selected pair cell has eight anchors and no arm has a rank rescue, leaving no independent evidence for coefficients |

## 5. Baseline parity and leak status

- The last cell (cell 30) of `casmi26-p514-kz.analog.ipynb` is byte-for-byte `analog_cell.py`, SHA-256
  `6cf24cdba62eae73110f0803c2082a93dde85bd2f47bd34c5fc179e6f75158c1`. Its cell 17 also matches the
  helper source used here.
- Native retrieval reproduces all **426 warm + 226 cold + 149 colder = 801** reference anchors at the
  same query/rank/library key, with maximum absolute cosine difference **0**.
- Before voting, each query's raw InChIKey-14 and stereo-stripped tautomer-canonical key are excluded.
  A separate audit recomputed the frozen competition `metric_identity` — canonical InChIKey-14 plus
  heavy-atom composition — for all **2,421** arm-anchor rows against all 100 available truth SMILES.
  Hits: **same metric 0, same canonical key 0, same raw key 0** in every scenario.
- All 100 scoring jobs completed. The native warm exact `mrr5` parity with `an_var.md` is 0.10667.
- Retrieval took 1,056.5 / 183.6 / 180.7 s warm / cold / colder; shared scoring took 283.7 s. Total
  measured retrieval-plus-scoring time was about 28.4 minutes.

## 6. Decision and reproduction

Do not change the shipped analogue cell. Cross-adduct anchors are sparse after the native top-five
competition, the strict new-molecule mechanism adds no coverage, and the only exact-list movement is
one cold harm. A deployment cell would add retrieval time and failure surface without a measured
benefit, so the GO-only drop-in `.py` was not written. `submission.csv` was never read or modified.

Reproduce locally:

```
py -3.14 -X utf8 analysis/deepseek/an_xadd_selftest.py
py -3.14 -X utf8 analysis/deepseek/an_xadd_retrieval.py --scenario warm
py -3.14 -X utf8 analysis/deepseek/an_xadd_retrieval.py --scenario cold
py -3.14 -X utf8 analysis/deepseek/an_xadd_retrieval.py --scenario colder
py -3.14 -X utf8 analysis/deepseek/an_xadd_score.py --scenarios warm cold colder --workers 6 --draws 10000
py -3.14 -X utf8 analysis/deepseek/an_xadd_audit.py --scenarios warm cold colder
py -3.14 -X utf8 analysis/deepseek/an_xadd_finalize.py
py -3.14 -X utf8 analysis/deepseek/an_xadd_cases.py
```

Research code is `an_xadd_{probe,retrieval,score,audit,finalize,cases,selftest}.py`. Raw edges,
anchors, per-query scores, bootstrap summaries, parity/leak audits, logs, and changed-case details are
under `analysis/deepseek/work/an_xadd*`. No Kaggle, web, NIST, push, or submission was used; all task
writes are under `analysis/deepseek/`.
