# Registering `e180lib` in `kaggle/p500/make_variant.py`

`e180lib` is a pure **append** variant: it replaces no existing text, so `V['e180lib']` is empty and the cell is
inserted as the last notebook cell (after UNIQ, which writes `submission.csv`).

## 1. The three edits (nothing else)

**(a) after the `npl05c`/`graft`/`formula` block, before `name = sys.argv[1]` (line ~92):**

```python
# e180lib = the enveda-180 train library as a first-class reference library (last cell, after UNIQ)
V['e180lib'] = []
INSERT['e180lib'] = (None, Path(__file__).parent / 'e180lib_cell.py')
```

`head=None` makes `make_variant.py` append at `len(nb['cells'])`, i.e. after the two closing markdown cells — still the
last code cell executed, which is what this cell needs (it edits the `submission.csv` UNIQ wrote). No `DS[...]` entry:
the cell reads only `train.parquet` / `test.parquet`, which come from the existing competition source
`enveda-CASMI26-molecule-id-mass-spectra` in `kaggle/p500/kernel-metadata.json`. No new `dataset_sources`, no
`PATCH_VT`, no text replacement in `V` (so every `assert hits == 1` loop is a no-op and cannot fail).

**(b) add the variant to the markdown-emptying condition (line 133), because the cell pushes the notebook over the
~1 MiB push limit otherwise:**

```python
if name in ('graft', 'graftu', 'graftu3', 'graftus', 'graftn', 'graftun', 'formula', 'formulap', 'lookup',
            'e180lib'):
```

Measured with the final `e180lib_cell.py` (18,893 B) against the current `casmi26-p500.ipynb`:

| notebook | JSON bytes | vs 1 MiB (1,048,576) |
|---|---:|---:|
| cell appended, markdown kept | 1,059,368 | **−10,792 (over, 400 Bad Request)** |
| cell appended, markdown emptied | 1,002,465 | +46,111 (safe) |

**(c) nothing else.** `kernel-metadata.json` is copied from `kaggle/p500/` and `DS.get('e180lib', [])` is empty, so the
build is a one-line `python make_variant.py e180lib`.

## 2. What the cell does at run time

- Appends `e180lib` after the VT/UNIQ cell. Flags at the top: `_EL_ON`, `_EL_MIN_COS=0.90`, `_EL_TOPK=8`,
  `_EL_RANK1=False`, `_EL_DPREC=0.01` Da, `_EL_MAXQ=3`, `_EL_CAP_S=900`, `_EL_COMMIT_DRY=False`.
- One streaming pass over the 1,153,785 `enveda-180` rows in `train.parquet` (no per-molecule re-scan), same-adduct
  precursor window ±0.01 Da, modified cosine (sqrt intensity, 0.02 Da bins, top 80, `mz <= precursor + 1`).
- Excludes the molecule's own duplicate structure by its `inchikey14` (the same column
  `work/validation_intel/visible_test_truth.parquet` labels), and every row with cos ≥ 0.999.
- Inserts survivors after the incumbent rank-1 block in cosine order (or at rank 1 when `_EL_RANK1`), 25 long, one per
  metric key (`src/metric.py` `ik14`: tautomer-canonical first 14 InChIKey chars).
- Audit `e180lib_audit.json`, dry output `e180lib_dry.csv`, pre-image `submission_pre_e180lib.csv`. A commit run
  **applies** by default; set `_EL_COMMIT_DRY = True` for a dry commit. Any exception keeps `submission.csv`
  byte-identical and raises in a commit run.

## 3. Local verification

```
python analysis/e180lib/harness.py     # 32/32 checks, fake 4-molecule input, no Kaggle
```

The harness covers: new structure at cos 0.972 -> rank 2 (rank 1 with `_EL_RANK1=True`), no duplicate structure,
25 entries; best hit already in the incumbent -> counted, slots unchanged; no reference rows -> line byte-identical;
the annotation's non-self row at cos 0.972 -> excluded, `best_is_annotation` counted; commit-apply vs commit-dry byte
checks; injected exception -> fail-closed.

Real run on the local 400 visible test molecules (incumbent = `analysis/uniqpost/work/submission.csv`):

| stage | s |
|---|---:|
| read train/test + 993 query signatures | 5.6 |
| enveda-180 streaming scan (176,323 rows scored) | 54.8 |
| fuse + validate + render | 1.2 |
| **total** | **61.7** |

`changed` 69 / `protected` 331 / `inserted` 105, `already_in_incumbent` 0, `best_is_annotation` 323,
`n_ref_rows_median` 129, `best_cos` p10/p50/p90 = 0.296 / 0.630 / 0.946, `frac_best_ge_090` 0.174,
`frac_best_ge_095` 0.091. The annotation join reproduced all 400 truth `inchikey14` values exactly, rank 1 was kept
for all 400 lists, and none of the 105 inserted structures is any molecule's annotation structure.
