DONE — 2026-12-05

# AN-KEY — the metric's own identity, and whether pre-dedup variants should be summed

**Verdict: NO-GO on both questions.** The metric identity is a bookkeeping defect, not a scoring lever:
on the 348 real v66-SIM lists there are **0 collisions and 0 key mismatches**; only the analogue-merged
lists carry collisions (29/307 lists, 43 wasted slots), and compacting every one of them is worth
**+0.00056 MRR@25** (2 lists improve, 0 worsen). For aggregation, `max` (the incumbent's own dedup rule,
`dedup_order` in `an_full_bench.py` keeps the max) is not beaten: literal `sum` is **−0.034 to −0.092 MRR**
(95 % CI excludes 0 in 2 of 4 conditions), and untempered `lse` is **+0.006 to +0.012** with a CI that
crosses 0 in **all four** conditions. No drop-in cell is proposed.

The one-line mechanism: variants of one official identity are overwhelmingly **the same structure drawn with
different stereo/tautomer strings, scoring identically** (34/35 warm and 25/26 cold truth groups have zero
score spread). `sum` therefore multiplies a molecule's score by how many times it was re-drawn, and `lse`
adds a pure `log(k)` bonus. That is candidate-generation redundancy, not evidence.

## Defaults rejected

Written before any key, collision or rank outcome was computed (`an_key_prereg.md`):

1. **Canonicalise the tautomer first, then strip stereo / truncate InChIKey-14, and use that key everywhere.**
   Rejected because the task fixes the opposite order and the frozen scoring cell must settle it. A
   chemically plausible ordering is not the board's identity; the two orders provably disagree (below).
2. **Group every repeated key in `rank_rows.parquet`, sum `fused_score`, and rerank.** Rejected because
   the dump's repeats are not proven pre-dedup variants — the v69-fair `rank_rows` have **zero** identity
   multiplicity across 234 rows, so a sum there would be a sum of post-fusion echoes. Summation must be
   tested only on a source whose rows are known to sit before `dedup_order`.
3. **Scan lse temperatures / gates on all 307 SIM molecules and ship the best.** Rejected because the
   bench would be both the fit and the report, and `fused` is a z-score sum, not a log probability. The
   preregistered arms are therefore fixed: `max`, literal `sum`, untempered `lse`, no threshold, no
   temperature, all four conditions reported.

Checks on the retained choices:

- **Official key = `f47.py`.** Fit another project? No — it *is* this competition's scorer and depends on
  this notebook's exact RDKit order. Most would try first? Yes — call `chem.score_key`, or `MolToInchiKey`
  on the raw SMILES. Why here: only `f47` is AST-identical to the scoring notebook.
- **Evidence source = rerun `an_full_bench.job`'s `fused` array.** Fit another project? No — it depends on
  this repo's window, spectra, neighbour parquets and `z`. Most would try first? Grep `rank_rows.parquet`
  and sum its repeated keys. Why here: the dump has **zero** identity multiplicity, so only the transient
  fused array is demonstrably pre-dedup.
- **Populations = base / merged / 12 certified nn480 ids / three local commit CSVs, with p487 and p524
  excluded.** Fit another project? No — these are this repo's commit artefacts. Most would try first? Pool
  every `submission.csv` into one 400-row collision rate. Why here: 388/400 rows are single-`CCO`
  placeholders and p487 is a dummy fast commit, so pooling would fabricate the denominator.

## 1. Official identity

`f47.canonicalize_smiles_to_ik14` is **AST-identical** to the function in
`ref_notebooks/metric_now/casmi-mean-reciprocal-rank.ipynb` (`function_ast_identical=true`, both sha256
`e6223202…58b7e`; RDKit 2026.03.3). Order: parse → `RemoveStereochemistry` → `TautomerEnumerator.Canonicalize`
→ `MolToInchiKey(...)[:14]`.

The order matters, and the old `chem.score_key` (tautomer first) fails the minimal regression pair:

| SMILES | f47 / notebook | old `score_key` |
|---|---|---|
| `C=C(C)C1CCC2CCC(=O)C=C2C1` | `UMCVTKGFWFSNGJ` | `UMCVTKGFWFSNGJ` |
| `C=C(C)[C@@H]1CCC2CCC(=O)C=C2C1` | `UMCVTKGFWFSNGJ` | `PUSIBJUZNMNGHT` |

A neighbouring stereocentre constrains `TautomerEnumerator`, so the tautomer-first key lands on a different
connectivity. But this pair is a constructed trap: over every unique structure that reaches an audited list
(**8,558** base, **7,622** merged, **326** commit strings) the old key and the official key agree on **every
row, every rank-1, and every collision group**.

## 2. Bookkeeping on real 25-lists

| population | lists | rows | lists w/ collision | groups | excess slots | rank-1 in collision | key mismatch rank-1 / row / unique | invalid |
|---|---|---|---|---|---|---|---|---|
| v66 SIM base (`final_rank ≤ 25`) | 348 | 8,662 | **0** | 0 | 0 | 0 | 0 / 0 / 0 | 0 |
| `an_hedge` merged, status=ok | 307 | 7,675 | **29 (9.4 %)** | 39 | 43 | **13** | 0 / 0 / 0 | 0 |
| `an_hedge` all 348 (base rows included) | 348 | 8,662 | 29 (8.3 %) | 39 | 43 | 13 | 0 / 0 / 0 | 0 |
| nn480 12 processed ids | 12 | 300 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | 0 |
| nn480 all 400 rows (secondary) | 400 | 688 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | 0 |
| 3 further local commit CSVs | 36 | 900 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | 0 |
| p487 dummy fast commit (excluded) | 400 | 10,000 | 0 | 0 | 0 | 0 | 0 / 0 / 0 | 0 |

- The base lists are clean: two are short (`m_s08f20` n=5, `m_sc766d` n=7) and are reported, not padded.
- Every collision is a merge artefact: the analogue merge inserts a second string of an identity already in
  the list. Example `m_s0121a`: ranks 4, 6 and 14 hold three variant strings of `ZLVNFCFMGSHKCP`.
- The wasted slots are almost worthless in metric terms. Compacting duplicates in the 307 merged lists (306
  with a truth rank) moves MRR@25 **0.694260 → 0.694818**, **Δ +0.00056**, 2 lists improve
  (`m_s5d366` 16→15, `m_s9f521` 3→2) and none worsen.
- `kaggle/p524` has **no output directory on disk** (only the notebook and metadata), so there is no p524
  list population. The local 400-row CSVs are **388 single-`CCO` placeholders + 12 real 25-lists**; they are
  counted as 12 visible lists, never as 400. `kaggle/p487_out` contains 400 lists over 25 unique dummy SMILES.

## 3. Max vs sum vs lse on pre-dedup scores

No materialised pre-dedup score dump exists (`v69-fair` has 0 identity multiplicity), so the experiment
reruns `an_full_bench.job`'s exact full-window path — `fused = z(model) + z(analogue)`, top five anchors,
cosine powers 1 and 4, λ=1 — on the 100-molecule big-depth tier bench, and only then groups by f47 identity.
Reconciliation against the old bench is exact: **0 mismatches** on 72/71 warm and 32/31 cold comparable
molecules. (The aggregates are not directly comparable — the old run averaged `rep_full1` over all 100 tasks
with 72 hits, while these arms are averaged over the 89 warm / 68 cold tasks that have a usable analogue
set, 11 and 32 having none — so the check is per-molecule rank, not the mean.) Leak guard: warm 659/659 and
cold 226/226 neighbour rows retained; **0 rows** matched the query's own raw key or f47 identity, so the
frozen neighbour files are already self-free. Errors: 0.

| condition | n | `max` MRR@25 | `sum` ΔMRR@25 [95 % CI] | sum W/L/T | sum rank-1 W/L | `lse` ΔMRR@25 [95 % CI] | lse W/L/T | lse rank-1 W/L |
|---|---|---|---|---|---|---|---|---|
| warm, cos¹ | 89 | 0.569943 | **−0.091899** [−0.169769, −0.016616] | 12/28/49 | 6/12 | +0.011657 [−0.007857, +0.032457] | 10/6/73 | 2/1 |
| warm, cos⁴ | 89 | 0.547406 | **−0.060486** [−0.132833, +0.012007] | 11/26/52 | 7/10 | +0.006313 [−0.009886, +0.020185] | 10/5/74 | 0/1 |
| cold, cos¹ | 68 | 0.264748 | **−0.063074** [−0.129224, −0.002501] | 13/17/38 | 2/6 | +0.008804 [−0.004132, +0.027449] | 5/4/59 | 1/0 |
| cold, cos⁴ | 68 | 0.257903 | **−0.034096** [−0.097413, +0.024479] | 12/14/42 | 3/4 | +0.010170 [−0.004297, +0.029412] | 6/4/58 | 1/0 |

(`p(Δ≤0)` for sum: 0.992 / 0.948 / 0.979 / 0.869; for lse: 0.117 / 0.198 / 0.129 / 0.112. All intervals are
20,000-draw molecule-paired percentile bootstraps, each condition resampled within itself.)

Two controls settle what is being measured:

- **Identity dedup is inert.** `max` minus first-row-per-identity on the same official keys:
  warm cos¹ **−0.000562 [−0.001685, 0]**, warm cos⁴ **−0.000047 [−0.000140, 0]**, cold exactly 0. The
  same holds against the raw-key order (0.5705 vs 0.5699 warm cos¹). So the choice between max, first
  occurrence and raw-key dedup is immaterial here; every effect below is the aggregation.
- **`sum` is dominated by duplicate rows.** Recomputing `sum` without string dedup (exact duplicate SMILES
  counted again) loses a further **−0.151 / −0.156 / −0.088 / −0.109 MRR** on the 89/68 molecules that have
  exact duplicate rows; `lse` moves −0.005 / +0.013 / −0.002 / +0.003, i.e. it is count-insensitive.

### Why the two arms move

Warm rows: 1,352,460 scored rows → 1,204,635 distinct SMILES → **1,103,545 identities**, 147,825 exact
duplicate rows (10.9 %), 101,090 excess variant strings, 96,409 multi-variant identities (8.7 %), largest
group 32. Cold: 1,075,755 → 961,222 → 882,338, 114,533 exact duplicates (10.6 %), 78,884 excess, 75,248
multi-groups (8.5 %).

- **The truth is ~4.5× enriched for variants** (35/89 = 39.3 % warm, 26/68 = 38.2 % cold, against 8.7 % /
  8.5 % background) — a real property of candidate generation, and the reason the arms move at all, with
  `lse` landing positive.
- **But the enrichment is not independent evidence.** 34/35 warm and 25/26 cold truth multi-groups have
  **identical scores on every variant** (median and p90 spread 0.0). Zero spread means the extra strings are
  not extra readings of the spectrum: after stereo removal the scorer cannot tell them apart, so the group is
  one scored answer repeated.
- **`sum` rewards whoever was re-drawn most.** Every one of its rank-1 losses is a truth with one string
  displaced by a 2–5-variant decoy (e.g. `BDYGBSDHVZVLKO` 1→6, `VOENMXBRKPVOGF` 1→9); every win is a
  multi-variant truth multiplying past the previous top. That is the duplicate-generation failure the prereg
  warned about, measured: competitors have 96k multi-variant groups, so the doubling tax dominates.
- **`lse`'s entire rank-1 record is the truth's own duplicate.** All four `lse` rank-1 wins
  (`NLIVZMSIOYCGNJ` ×3, `OFDZAKBIJSOTDY` ×1) are truths with a second identical-scoring string; both losses
  (`YGTZAWQTXGGNMY`, `XARMYQRXUOOKTL`) are singleton truths displaced by a multi-variant decoy. The
  `log 2` bump is not a ranking signal that transfers: on hidden molecules whose truth is absent (the
  board's ~39 %), or present once, it is exactly zero.

## Verdict and what would change it

- **Question 1:** the official identity is reproduced exactly; the base lists are clean. The only defect is
  the analogue merge, worth **+0.00056 MRR**. Fix it as hygiene (dedup the merged list by identity, keeping
  the earlier-ranked row), not as a scoring change; there is no 0.011-point opportunity here.
- **Question 2:** keep `max`. `sum` is clearly worse; `lse` is the only arm with a positive sign in all four
  conditions, but its CI includes 0 everywhere, and its mechanism is re-drawing the truth rather than
  evidence about it. `lse` would only become interesting on a much larger clean bench that can resolve
  +0.01, and even then it should be a rank-1-only tie-break with a frozen rule, not a merge-wide change.
- **What would overturn this:** a hidden-set population where the truth's variant multiplicity is known
  independent of the candidate generator, and where `lse` still wins with a CI above 0 on a held-out half.
  Nothing on disk supplies that population.

## Reproduction

```
py -3.14 -B -X utf8 analysis/deepseek/an_key_official_check.py
py -3.14 -B -X utf8 analysis/deepseek/an_key_bookkeeping.py
py -3.14 -B -X utf8 analysis/deepseek/an_key_evidence.py --workers 8 --out an_key_evidence.json
py -3.14 -X utf8 analysis/deepseek/an_key_hedge_ceiling.py
py -3.14 -X utf8 analysis/deepseek/an_key_mechanism.py
```

Outputs under `analysis/deepseek/work/`: `an_key_official_check.json`, `an_key_bookkeeping.json`,
`an_key_evidence.json` (3,426 s, 8 workers), `an_key_hedge_ceiling.json`, `an_key_mechanism.json`,
`an_key_evidence_view.txt`. Sources hashed in the evidence payload.
