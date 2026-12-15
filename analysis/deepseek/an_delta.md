# AN_DELTA — the precursor delta as a clue

**Verdict: NO-GO.** The delta is a mass-domain clue, and the ±10 ppm window has already spent the
mass domain: at 370 Da the window is not a set of formulas, it is a handful of enormous isobaric
classes. A **perfect** `formula = anchor + delta` oracle narrows 18,488 tier rows to **3,422**
structures sharing the truth's formula (median over the bench: **5,636**, and 0 of 89 molecules
leaves ≤25). The 5 slots need a resolution of five candidates. The idea's own ceiling — truth
rank 1 inside its formula class — is a harder ranking problem than the one the vote already
solves.

Measured on the deployed analog bench, warm, **CLEAN**. The resolution wall is a property of the
PubChem window, not of the library, so it holds cold as well; no cold run was needed to reach the
verdict.

## 0. Instrument and leak status

| item | value |
|---|---|
| instrument | `work/analog_var_neighbors_2ad.parquet` — the **deployed** retrieval (consensus library, `[M+H]+`/`[M-H]-`, τ 0.6 / top-100, keep-8) on `big_depth` |
| molecules | 89/100 have ≥1 anchor; 659 (molecule, anchor) edges |
| leak status | **CLEAN** — truth's own InChIKey-14 and its tautomer/stereo re-key excluded, as `analog_deployed.py` |
| stratum | timsTOF only (the whole bench is timsTOF class-3) |
| warm / cold | warm = full `train.parquet` library. Cold not run (see §4); the verdict does not move with it |
| truth structures | `train.parquet[inchikey14 == key]`, the lookup `analog_identity.py` established |

## 1. Design choices, and what they moved away from

The default move here is "match Δ to a textbook metabolite list (O, CH₂, glucuronide, sulfate,
acetyl, H₂O) and boost candidates whose formula equals anchor + modification". Two facts about
this project moved it:

1. **The library's own deltas are not textbook modifications.** I clustered the 659 deployed
   deltas at 5 mDa instead of using a list. Only **49/659 (7.4 %)** land within 5 mDa of any named
   modification; 610 match nothing. The largest clusters are `14.0157` (CH₂, 18), `2.0155` (H₂, 9),
   `26.0155` (C₂H₂, 8), `42.0103` (acetyl, 6), and then a long tail of sub-integer differences
   (`0.9881`, `1.0206`, `11.9998`, `27.0111`, `27.9932`, `2.9987`, `4.9952`) that no modification
   list contains. The deltas in this retrieval are mostly element substitutions, not biology.
2. **The stored `delta` has no sign.** `select_library_edges` keeps `abs(qprec - lprec)`
   (`nnet` cell, line 415). Every loss (−H₂O, −CO₂) is recorded as its gain, so any delta boost has
   to repair the edge record before it can test a hypothesis. The coverage below is therefore an
   *upper* bound: it was computed allowing both signs.

## 2. Coverage — the optimistic ceiling of the mechanism

Does the truth's formula equal some anchor's formula plus a delta-matched modification (either
sign, 5 mDa)?

| reading | molecules |
|---|---|
| any modification | **32 / 89 (36 %)** |
| natural-product-specific subset (prenyl, deoxyhexose, hexose, acetyl, CH₂, O) | 20 / 89 |

So on two thirds of the bench the mechanism cannot fire at all, and on the other third it fires
only because a 20-entry table is matched at 5 mDa against 8 anchors — a search wide enough to
produce coincidences. That is the generous ceiling, and it is already too small.

## 3. The wall: a formula is not a resolution

Boosting by formula replaces the vote's ranking with "rank inside one formula class". So the
question is how big a formula class is in the ±10 ppm window.

| quantity | median (89 molecules) |
|---|---|
| rows in the window | 14,227 |
| distinct tier InChIKey-14s | 11,597 |
| distinct **formulas** in the window | ~43 (probe: 18,488 rows → 43) |
| keys sharing the **truth's own** formula | **5,636** |
| molecules with ≤25 same-formula candidates | **0** |
| molecules with ≤5 | **0** |

The probe molecule `AHSCPFJTOKRTJP` (`C20H20FN3O3`, 18,488 rows) shows why: two isobaric classes
hold 62 % of the window — `C20H23N3O2S` (7,709 rows) and `C23H19N3O2` (3,673) — and the truth's own
formula is third at 3,422. These are combinatorial families, not near-duplicates: distinct
structures, same composition, same nominal mass. That is precisely the regime where the tier
score is useless (`mrr5` 0.0135) and where the analogue channel earns its keep.

The arithmetic consequence: even if the delta identified the truth's formula exactly, the truth
would still be one of ~5,636 structures, and the boost has to rank it there. Its ceiling is
`32/100 × 0.5 × 0.3555 = +0.057` — but only if the truth is **rank 1 among 3,422 same-formula
structures**, which is a strictly harder problem than the 18,488-row ranking the vote already
does at median rank 2–4. The realistic value is zero.

A soft boost does not rescue it either: re-ranking inside a 3,422-member class changes the score
only for candidates the vote already ranks, and the vote's misses are not concentrated in the
truth's formula class.

## 4. What was not run, and why it does not change the verdict

Cold (`enveda-180` and `pluskal_ms2` removed, the `an_cold.md` construction) was not rebuilt: it
costs a 5-minute library build plus a 10-minute retrieval, past this job's 45 minutes. It cannot
change the answer — §3 counts structures in the PubChem window, which is independent of which
spectra are in the library. A cold run would only shrink the 36 % coverage.

## 5. The measurement worth keeping

The window's real structure is the formula family: **43 formulas, two of them holding 62 % of the
rows**. That is a fact about the tier no earlier note states, and it reframes the channel. If a
delta is worth anything, it is as a *family* prior ("the query is a CH₂ homologue, so its
composition is one step up"), not as a formula equality. A family prior prunes 43 classes to
O(1) — and the vote still has to rank inside the surviving class, which is where the current
cell already works. That is the successor experiment, not this one.

## 6. Files

| file | content |
|---|---|
| `an_delta_cov2.py` / `work/an_delta_cov.json`, `.txt` | delta clustering at 5 mDa; formula reachability with both signs, 36 % |
| `an_delta_formula_sets.py` / `work/an_delta_formula_sets.{parquet,json}`, `.txt` | same-formula class size per molecule, median 5,636 |
| `an_delta_probe.py` | one-molecule formula census (18,488 rows → 43 formulas; class sizes) |
| `an_delta_cov.py` | first version; kept only as the record of the `sanpier_key` lookup error |

## 7. Ten-line summary

1. Verdict: NO-GO — the delta cannot supply the resolution the 5 slots need.
2. Only 49/659 deployed anchors (7.4 %) have a Δ within 5 mDa of a named modification; 610 match none.
3. The stored Δ is `abs()`; the sign is gone, so a loss and a gain are the same number.
4. Allowing both signs, the truth's formula is reachable from an anchor for 32/89 molecules (36 %).
5. A ±10 ppm window at 370 Da holds ~43 formulas, not thousands: they are isobaric families.
6. The truth's own formula is shared by a median of **5,636** tier structures; 0/89 molecules ≤25.
7. So a perfect formula oracle still leaves rank ~5,636; the mechanism's ceiling is +0.057 and unreachable.
8. The window's two largest classes hold 62 % of its rows — a fact worth keeping for a family prior.
9. Cold was not rebuilt (cost); it cannot move the verdict, which counts the window, not the library.
10. No patch. The successor idea is a family prior, not a formula match.
