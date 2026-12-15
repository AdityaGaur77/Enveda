# Formula tier — offline evaluation on the 250-molecule NP panel

Does restricting a molecule's candidate universe to the molecular formula of its known answer help, hurt, or do
nothing? Measured on `ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark` (250 `enveda-np-examples`
structures, 1,184 timsTOF spectra) under the three published masks.

**How the formula is obtained (the offline analogue of the test-time free lunch).** On the hidden test every query is a
spectrally identical duplicate of an `enveda-180` train row, so the query's formula is the formula of that duplicate's
structure. The panel has no such duplicate, so the same condition is simulated by computing the formula from *the
truth's own structure* with `rdkit.Chem.rdMolDescriptors.CalcMolFormula` (never from a spectrum) and then letting the
mask decide only which candidates are visible. The RDKit formula equals the formula the benchmark itself publishes for
the truth row in 250/250 molecules, and in 599/599 of the (mask, molecule) rows where a truth row exists.

**Masks.** `lib` = everything visible; `nospec` = the structure's own spectra hidden, structure stays in the pool;
`dbdrop` = the structure removed from the pool (the truth can then only come back through the analogue generator, which
happens for 99/250 molecules — the benchmark's own reach, and the reason the `dbdrop` ceiling is 0.396).

Nothing is ever added to a candidate table: a universe is always a subset of the rows the benchmark published for that
mask, so `dbdrop` never gets the truth back through a key→structure lookup (asserted, A5).

## Results

`frag_rescore.py` at its shipped `DEFAULT_CFG` (w2 = 0.6, linear intensity, 0.005 Da, H shifts −2..+3), no knob tuned
on this panel. `formula_universe_ranked` ties are broken by the incumbent order; a candidate whose structure is not
available offline gets the null fallback (`tanimoto_to_null` = 0, i.e. the fingerprint term has no reference and ranks
below every scored candidate).

| mask | n | MRR@25 incumbent | MRR@25 filter-only | MRR@25 universe-ranked | top-1 incumbent | top-1 filter-only | top-1 universe-ranked | same-formula universe mean / median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `lib` | 250 | **0.9800** | **0.9800** | 0.2933 | **0.964** | **0.964** | 0.192 | 107.4 / 86.5 |
| `nospec` | 250 | **0.9883** | **0.9883** | 0.3242 | **0.980** | **0.980** | 0.220 | 92.4 / 67.0 |
| `dbdrop` | 250 | **0.3605** | **0.3605** | 0.0817 | **0.340** | **0.340** | 0.044 | 91.7 / 66.5 |
| overall (750 rows) | 750 | **0.7763** | **0.7763** | 0.2331 | **0.761** | **0.761** | 0.152 | 97.2 / 72.0 |

### Diagnostics

| mask | truth in universe | truth retained by the formula filter | slots dropped from the incumbent 25 | list length after filter / after backfill | structure coverage of the universe | truth's median rank by frag score | random-order MRR@25 (given truth) |
|---|---|---:|---:|---:|---:|---:|---:|
| `lib` | 250/250 | 250/250 (100%) | 2.30 | 22.70 / 22.94 | 76.3% | 8 of 86.5 | 0.092 |
| `nospec` | 250/250 | 250/250 (100%) | 3.99 | 21.01 / 21.38 | 85.7% | 7 of 67 | 0.142 |
| `dbdrop` | 99/250 | 99/99 (100%) | 4.15 | 20.85 / 21.17 | 85.6% | 12 of 66.5 | 0.079 |

Derived check (`formula_filter_backfill`): refilling the dropped slots with the next same-formula candidates in
incumbent order restores the list length and changes MRR@25 in 0/750 rows (asserted, A8). `formula_universe_ranked_struct_only`
is numerically identical to `formula_universe_ranked` because the truth's structure is always resolvable whenever the
truth is in the universe.

### Assertions (all pass; the script exits non-zero if any fails)

| id | claim | result |
|---|---|---|
| A1 | the formula filter never lowers MRR@25 for any molecule | PASS — min per-molecule delta 0.000e+00, 0/750 worse, mean +0.0000 |
| A2 | it never lowers hit@25 | PASS — identical in 750/750 rows |
| A3 | it never drops the truth when the truth was in the top-25 | PASS — 599/599 rows |
| A4 | the target formula equals the published truth-row formula | PASS — 599/599 rows |
| A5 | the truth never re-enters a `dbdrop` universe | PASS — lib 250/250, nospec 250/250, dbdrop 99/250 present, 0 added |
| A6 | the incumbent reproduction matches the published numbers | PASS — 0.980000 / 0.988308 / 0.360533 exactly |
| A7 | the query spectra match the panel's own spectrum counts | PASS — 1,184 spectra, 250/250 molecules |
| A8 | filter + same-formula backfill is free | PASS — 0/750 rows change |

## Verdict

The formula filter is provably lossless and empirically a no-op for accuracy: dropping wrong-formula candidates can
only move an answer up or leave it in place, the truth always carries the target formula (A4), so MRR@25 and top-1 are
non-decreasing — and measured per molecule across all 750 (mask, molecule) rows the change is exactly zero (A1–A3),
because on this panel no wrong-formula candidate ever sat above the truth. What it does buy is cleanliness: 2.3 of 25
slots on `lib`, 4.0 on `nospec` and 4.1 on `dbdrop` (9–17%) are provably wrong and can be refilled with same-formula
candidates at no cost (A8), which is worth having but is not where the missing points are. Re-ranking the
formula-restricted universe with the cheap MetFrag-lite score, however, is much worse than the incumbent everywhere it
matters — 0.324 vs 0.988 on `nospec` (−0.664) and 0.082 vs 0.361 on `dbdrop` (−0.279; 0.206 vs a 0.079 random baseline
on the 99 molecules where the truth is reachable, with a median answer rank of 7–12 among 67–87 same-formula isomers) —
so the score carries real but weak signal (2.3–3.2× random) and cannot stand in for the fingerprint/popularity ranker.
**Recommendation: apply the formula as a filter plus same-formula backfill on the incumbent order (free, provably
non-lossy), and do not let an untrained fragmentation score re-order the formula universe.** One caveat on the word
"provably": the proof is conditional on the formula being exactly right — it is exact here by construction, but on the
test it is inherited from a same-formula decoy annotation, and a same-*mass* rather than same-*formula* decoy would
silently delete the truth. Also note the panel understates the filter's cleanup value: its main-channel table is
already mass-window narrow — the median molecule's same-formula universe is 67–87 of the 114–129 candidate rows it is
drawn from — while the real test window is ~7,800 PubChem rows per molecule.

## Caveats

* The panel's main-channel candidate table is formula-homogeneous (a median 72 same-formula candidates inside a table
  that averages 119 rows), so this harness measures the effect of the filter *inside* an already-narrowed list; on the
  test the filter removes far more.
* Candidate structures are resolved offline from 12 local key→structure tables: 24,705 / 31,631 distinct candidate keys
  (78%), 82% of all same-formula universe rows (76–86% per mask). The unresolved rows are analogue-generator products;
  they take the null fallback. The truth itself is always resolvable when present, so the comparison is not biased by
  missing truth structures.
* The incumbent is the panel's published main channel (`pop mu=0.15 top60`), which is strong here partly because the
  ranker and its feature resources may have seen these molecules, and under `lib` because the answer's own spectrum is
  in the library. Neither inflates the formula-universe-ranking conclusion.
* `frag_rescore` is untrained and documented as a fusion term (+0.065 MRR over a common baseline on a 241-structure
  isomer panel), not a standalone ranker; this harness uses it exactly as shipped, unscaled and unfused.
* Public-board noise on ~130 molecules is ±0.016, so differences below ~0.008 are ties — every delta reported here is
  10–40× larger than that.

## Commands

```
python analysis/formula_eval/formula_eval.py             # main run, 128 s on CPU, uses cache/
python analysis/formula_eval/formula_eval.py --rebuild    # recompute cache/ (spectra, formulas, structures)
python analysis/formula_eval/formula_eval.py --limit 6    # smoke test, panel-wide assertions marked skipped
```

## Files

| path | content |
|---|---|
| `analysis/formula_eval/formula_eval.py` | the harness (formula derivation, three masks, three + one strategies, assertions, results) |
| `analysis/formula_eval/frag_rescore.py` | the MetFrag-lite scorer, copied verbatim from `kout_vt/frag_rescore.py` (not edited) |
| `analysis/formula_eval/results.json` | per-mask metrics, diagnostics and assertion outcomes |
| `analysis/formula_eval/per_molecule.csv` | one row per (mask, molecule): each strategy's RR, universe size, truth availability |
| `analysis/formula_eval/cache/panel_spectra.parquet` | 1,184 panel spectra (cached from `data/train.parquet`) |
| `analysis/formula_eval/cache/truth_formula.parquet` | per-molecule formula computed from the truth structure |
| `analysis/formula_eval/cache/panel_structures.parquet` | key→SMILES for 24,705 candidate keys |
| `analysis/formula_eval/RESULTS.md` | this file |
