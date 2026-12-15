# FORMULA cell (kaggle/p500/formula_cell.py) - local verification notes

Exploits the 11-27 forensics: every visible test spectrum is an exact duplicate of an `enveda-180` train row, so the
duplicate row's **molecular formula** is the test molecule's formula (its structure is not).

Three modes, selected by `_FT_MODE`:

| mode | what it does |
|---|---|
| `hybrid` (default) | drop every incumbent candidate whose formula != the known formula, keep the surviving order, backfill to 25 from the same-formula `enveda-180` structures ranked by `frag_rescore` |
| `pure` (probe) | rank the whole same-formula `enveda-180` set (decoy removed) from scratch, top 25 |
| `lookup` (probe) | rank 1 = the duplicate row's own SMILES (the annotation); ranks 2..25 = same-formula structures ranked by the best modified cosine over this molecule's own test spectra |

## Facts re-measured here (real `data/test.parquet`, `data/train.parquet`, 1213 spectra / 400 molecules)

| probe | result |
|---|---|
| join on (mz 4 dp, adduct) | **not unique**: up to 235 enveda-180 rows per spectrum, 316/400 molecules hit >1 structure, 58 spectra see 2 formulas |
| join on (mz 4 dp, adduct, num_peaks) | unique structure for 1175/1213 |
| join on (mz 4 dp, adduct, num_peaks, base_peak_intensity) | **unique 1213/1213** (this is what the cell uses) |
| decoy ppm vs observed precursor under the observed adduct | median 2.05, p99 4.12, max 4.64 ppm (threshold 5) |
| accepted formulas | 400/400 molecules, 370 distinct formulas |
| same-formula enveda-180 space | 21,464 structures before the decoy drop, 26,356 after (median 30.5, max 435 per molecule) |
| formulas whose only enveda-180 structure is the decoy | 18 molecules -> empty-universe guard, incumbent list untouched |
| runtime (hybrid / pure, 400 molecules, CPU, local) | 73-142 s / 61-108 s (two runs, machine load varies; RDKit formulas 29-60 s, frag_rescore 22-60 s, join 5-12 s) |
| runtime (lookup, 400 molecules, CPU, local) | 70-83 s (structures 29-35 s, sibling-spectrum scan 23-25 s, scoring 8-10 s, join 5-6 s) |

## Lookup mode

Spec: rank 1 is the annotation; the rest are the same-formula `enveda-180` structures that have a **sibling** spectrum
(same adduct, `|Δprecursor| <= 0.01 Da`) scored by the best modified cosine over the molecule's own test spectra
(0.02 Da bins, sqrt intensity, top 80 peaks, `mz <= precursor + 1.0`). Every structure whose inchikey14 equals the
annotation's is excluded, so the annotation cannot be listed twice; structures with no scorable sibling spectrum are
appended in universe order (top-up), then the list stops, so < 25 entries is legal.

The duplicate row is excluded **per query spectrum** (tight key `(mz 4 dp, adduct, num_peaks, base_peak_intensity)`),
not as a union over the molecule's spectra: a molecule with two test spectra has two annotation rows, and dropping both
structurally would throw away the evidence the other row carries.

Measured on the real data (`python analysis/formula/real_run.py lookup 400`, fabricated incumbent):

```
[lookup] rows=400 illegal=0 changed=400 accepted=400 rejected=0 formulas=370 single_formula_lists=400/400 dropped=10000 backfilled=292 empty_guard=0 rank1_kept=0
[lookup] timings {'scoring_s': 9.6, 'read_s': 0.2, 'structures_s': 35.4, 'join_s': 6.4, 'refs_s': 24.7, 'total_s': 82.5} wall 82.7s; changed-list length median 25 min 1 max 25
[lookup] annotation rows median 6; cos_best_annotation median 0.880 >=0.80 0.848 >=0.90 0.407
[lookup] cos_best_other median 0.629 >=0.80 0.320 | molecules with no scored candidate 25 | n_backfilled total 292 | lists < 25 169
```

`cos_best_annotation` = best cosine of the annotation against its **other** sibling rows (excluding the query's own
duplicate); `cos_best_other` = best cosine among the competing same-formula structures. 84.8% of molecules have
`cos_best_annotation >= 0.80` (42% under the earlier global-duplicate exclusion), i.e. the per-query exclusion is what
makes the annotation cluster visible. A repeat run measured the same lists at wall 70 s.

The sibling-spectrum scan streams `train.parquet` with `pyarrow.dataset` and only keeps peak signatures
(132,792 rows -> 73,953 after the precursor window prune, peak RSS ~1.9 GB). Do **not** add an `adduct.isin(...)`
filter: it materialises the filtered table and pushes peak RSS to ~6 GB.

## Commit behaviour

`_FT_COMMIT_DRY = False` (default): a commit run (`is_rerun=False`) **applies** the new lists by writing
`submission_pre_formula.csv` and atomically replacing `submission.csv`; `formula_dry.csv` is written too. Audit
`status` is `'applied'` (`'applied (rerun)'` for a rerun, `'applied (no list changed)'` when nothing changed).
`_FT_COMMIT_DRY = True` restores the old dry-run path (only `formula_dry.csv`, `submission.csv` untouched). Any
exception keeps the original bytes and raises in a commit run (fail closed).

## Harness (`python analysis/formula/harness.py`)

Fake env: FT-0001 (C10H16O; rank 1 wrong formula, camphor at rank 6, a second isomer at rank 8, the decoy is the
duplicate row, plus sibling rows for the lookup mode: the annotation at cosine 0.950 and camphor at 0.900), FT-0002
(precursor 999.1234, matches nothing -> untouched), FT-0003 (C7H6O2 whose only enveda-180 structure is the decoy ->
empty-universe guard). It also files a decoy under `gnps` (must be ignored).

```
hybrid  ok  FT-0001 9 -> 3 slots, rank1='CC1(C)C2CCC1(C)C(=O)C2', accepted=2 rejected=1, dropped=7 backfilled=1, FT-0002/3 byte-identical
pure    ok  FT-0001 -> ['O=C(C1CC1C)C1CCCC1', 'CC1(C)C2CCC1(C)C(=O)C2', 'CC1C(=O)C2CCC1C2(C)C'] (all C10H16O, decoy absent, 3/3 universe entries), no incumbent leakage
lookup  ok  FT-0001 -> ['CC1(C)C2CCC(C2)(C)C1=O', 'CC1(C)C2CCC1(C)C(=O)C2', 'CC1C(=O)C2CCC1C2(C)C', 'O=C(C1CC1C)C1CCCC1'] (rank 1 = the duplicate row, cos_best_annotation=0.950, cos_best_other=0.900, 3 annotation rows), FT-0002 byte-identical
commit-apply ok  submission.csv == the rerun lists, formula_dry.csv identical, status='applied'
commit-dry ok  submission.csv byte-identical, formula_dry.csv == the hybrid lists
closed  ok  missing test.parquet -> "FileNotFoundError('test.parquet')", submission.csv byte-identical
closed* ok  commit run raised FileNotFoundError, formula_dry.csv written, submission.csv untouched
frag    ok  frag_rescore used (no fallback), FT-0001 rank1='CC1(C)C2CCC1(C)C(=O)C2'
flags   ok  _FT_MODE (1x, hybrid), _FT_ON (1x) and _FT_COMMIT_DRY (1x) are unique -> replace safe
```

## Built notebooks (`python make_variant.py <name> vt509-nist`, verify with `check_cells.py` + `check_variants.py`)

| kernel | mode | bytes |
|---|---|---|
| `kaggle/vt509-nist-formula` | hybrid | 1,008,421 |
| `kaggle/vt509-nist-formulap` | pure | 1,008,419 |
| `kaggle/vt509-nist-lookup` | lookup | 1,008,421 |

Markdown cells are emptied for these variants (the base notebook is 1,038,796 B and Kaggle rejects pushes over
1 MiB = 1,048,576 B). The appended cell is 30,966 B, so all three stay ~40 KB under the limit and below the base
notebook, which already pushes.

Scripts: `probe_schema.py`, `probe_key.py`, `probe_tight.py` (key uniqueness), `probe_read.py` (filtered parquet read),
`proto_ab.py` (formula acceptance + universe), `probe_time.py` (frag_rescore cost), `probe_lookup.py`,
`probe_lookup2.py`, `probe_lookup3.py` (sibling-spectrum cost / isin scan), `check_lookup.py` (helper self-check),
`harness.py` (fake-environment test), `real_run.py` (end-to-end on the real data with a fabricated incumbent),
`check_cells.py` / `check_variants.py` (built notebooks).

(The incumbent lists in `real_run.py` are fabricated - local submission artifacts are scaffolds - so that run validates
runtime, the guards and the audit fields, not the score.)
