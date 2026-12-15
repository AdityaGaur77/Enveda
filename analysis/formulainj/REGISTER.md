# REGISTER — how to apply the FI patch (same-formula injection before ranking)

Status: **registered, not applied.** Nothing under `kaggle/` was modified. No push, no submit.
Audience: whoever owns the 0.509 line (`kaggle/vt509-nist`). Two hunks inside the pinned frozen blob + one inserted cell.

Read `RECON.md` first for why an appended cell cannot do this.

---

## 0. What is being changed

The candidate lists are built inside the frozen 0.465 notebook, which `runner.py` executes in a **subprocess**
(`analysis/formulainj/_frozen/mods/runner.py:13-17`, `scope={...}`, `exec(...)` per code cell). An appended cell runs
after that process has exited, so the only way in is to edit the frozen source and re-pin it.

| | shipped | patched |
|---|---|---|
| frozen cells | 59 | 60 (one code cell inserted before `f39`) |
| frozen blob sha256 | `d1e757c2…c5fd88` | recomputed by the script (`640a0984…` at the time of writing) |
| `f39` | unchanged | 2 hunks (outlined below) |
| outer notebook | 50 cells, 1,038,796 B | 50 cells, 996,298 B (markdown blanked: the patched blob crosses 1 MB, so the prose is dropped exactly as `kaggle/p500/make_variant.py:133-136` does; code untouched) |
| cell payload | — | raw 14.7 KB source, stored as a **7.9 KB zlib+base64 stub** |

The cell stores itself compressed because the frozen notebook is embedded as base64 in the outer notebook, whose
upload size Kaggle caps near 1 MiB. `fi_cell.py` is the readable source; the stub decompresses to it byte-for-byte
(asserted by the builder).

## 1. The two hunks (verbatim, for review)

**Insertion point**: the code cell that starts with

```
'''all molecules -> base lists (v3.6 spectra construction and ordering)'''
```

`fi_cell.py` is inserted immediately **before** that cell, i.e. immediately after the cell that ends with
`V = v1engine.V1FE(E, …)` (`f37`).

### Hunk A — stop the v19 popularity block hoisting injected rows (f39, lines 42-43)

Before:

```python
            pid_ = np.asarray(pids_); isg_ = pid_ < 0
            f_ = z_ + POOLPOP_MU * np.where(isg_, 0.0, POOL_POP[np.maximum(pid_, 0)])
```

After:

```python
            pid_ = np.asarray(pids_)
            isg_ = np.array([p < 0 and k not in FI_KEYS for p, k in zip(pid_, keys)], bool)  # FI: don't hoist injected rows
            mate_ = np.array([k in FI_KEYS for k in keys], bool)                               # FI: and give them no pool popularity
            f_ = z_ + POOLPOP_MU * np.where(isg_ | mate_, 0.0, POOL_POP[np.maximum(pid_, 0)])
```

`o_[isg_] = np.where(isg_)[0]` is a mask assignment that writes every `pid<0` row to the front of the list. Injected
rows have `pid=-1`, so without this hunk all `FI_N` of them would be placed ahead of the incumbent 25 and the
incumbent list would be destroyed. With the hunk: real generated rows (`isg_`) keep the shipped hoisting, injected
rows (`mate_`) join the pool rows and compete on `z_` alone (`POOLPOP_MU * 0`). With nothing injected both masks are
empty and the emitted order is byte-identical to the shipped one (harness A1).

### Hunk B — audit hook (f39, line 51)

Before:

```python
    BASE[mid] = (smis, keys, lib_max, scs, forms)
```

After:

```python
    BASE[mid] = (smis, keys, lib_max, scs, forms)
    FI_NOTE(mid, keys)                     # FI: which injected structures survived into the 25
```

`FI_NOTE` is defined unconditionally by the inserted cell (it is a no-op when `FI_ON=0`, `FI_DRY=1`, or the cell
failed), so this line is valid in every mode.

## 2. Build the variant notebook

From the repo root, on Windows:

```
python analysis\formulainj\patch_frozen.py ^
       kaggle\vt509-nist\casmi26-vt509-nist.ipynb ^
       kaggle\vt509-nist-fi\casmi26-vt509-nist-fi.ipynb
```

Expected output:

```
frozen cells      60 (+1)   bytes 388,366  sha256 640a0984ede12ae1...
f39 index         39  inserted FI cell at 39 (compressed: True)
notebook size     996,298 bytes -> kaggle\vt509-nist-fi\casmi26-vt509-nist-fi.ipynb
```

The sha changes whenever `fi_cell.py` changes; that is expected. What must not change is that the last two lines of the
build print the same sha the notebook pins — the script asserts it.

The script is deterministic and fails closed: it asserts both hunks appear exactly once, that the patched `f39`
compiles, and that the new `FROZEN_B64`/`FROZEN_SHA256` pair decodes back to the patched notebook. It writes only the
output path you give it.

`--no-compress` stores the readable cell instead (adds ~14.7 KB to the blob). Markdown is blanked whenever the patched
notebook exceeds 1,000,000 B — which it does even in compressed form, because the unpatched base is already 1,038,796 B
(60,469 of which is prose). That matches `kaggle/p500/make_variant.py:133-136`; every deployed variant does the same.
`--keep-markdown` disables the blanking but leaves the notebook above the Kaggle ceiling.

## 3. Kernel metadata (only these lines differ from `kaggle/vt509-nist/kernel-metadata.json`)

```json
  "id": "ditygr/casmi26-vt509-nist-fi",
  "title": "casmi26 vt509-nist fi",
  "code_file": "casmi26-vt509-nist-fi.ipynb",
```

Everything else (`dataset_sources`, `kernel_sources`, `competition_sources`, docker image, `NvidiaTeslaT4`) is copied
verbatim from `kaggle/vt509-nist/kernel-metadata.json`. `dataset_sources` needs **no** addition: the cell reads only
`train.parquet`/`test.parquet` from `COMP`, which the competition source already provides.

## 4. Flags

| flag | default | effect |
|---|---|---|
| `FI_ON` | `1` | `0` ⇒ no table is built, `V.E.candidates` is not wrapped, candidate lists are byte-identical |
| `FI_DRY` | `0` | `1` ⇒ build the table + write `fi_audit.json`, **do not** wrap (`status: "dry"`); the ~2-4 min pre-flight |
| `FI_N` | `40` | injected structures per molecule (clamped to 0…200) |
| `FI_CAP_S` | `0` | `>0` ⇒ stop injecting `FI_CAP_S` seconds after the cell starts; later molecules keep the incumbent list |

`FI_CAP_S` is referenced to the cell's own start, **not** `NB_T0`: `runner.py` builds an empty `scope` dict, so the
outer notebook's `NB_T0` does not exist in this process (verified — `grep NB_T0` over the frozen cells returns
nothing, and `_cells/c10.py:5` sets it in the outer kernel only). The audit records `t_ref: "FI_T0"`.

There is deliberately **no commit-dry flag**: this cell has no commit path. It cannot write `submission.csv` — it
changes the input of the incumbent ranker 40 lines earlier. `FI_ON=0` *is* the byte-identical dry run, and `FI_DRY=1`
is the "build the table, look at the counts, then decide" pre-flight that `_FT_COMMIT_DRY` provided in
`kaggle/p500/formula_cell.py`.

## 5. Pre-checks before pushing

1. **The blob decodes and the pin matches.** The builder asserts this; you can re-check independently with
   `python analysis/formulainj/_sha.py <notebook>` — declared and actual sha256 must agree, cell count must be 60.
2. **The inserted cell compiles.** `python -m py_compile analysis/formulainj/fi_cell.py`.
3. **Cell index.** `f39` must be the only cell whose source starts with `'''all molecules -> base lists`; the builder
   asserts it.
4. **Universe overlap** (worth eyeballing, it bounds the upside). In a kernel run this line is printed by the cell:
   `FI installed: <n> molecules, <m> same-formula structures, FI_N=40`. If `<n>` is far below 400 (p500 measured
   400/400 accepted, 370 distinct formulas, 26,356 alternatives), the join failed and you should stop and read
   `fi_audit.json.rejected` before submitting — the run is still valid, it just does nothing.
5. **Smoke first.** Run with `FI_DRY=1` in a throwaway kernel commit if you want the counts without touching the
   submission; then run the real one. Do **not** submit the dry run (it is the incumbent, unchanged).
6. **Do not stack this on `vt509-nist-formula`.** That variant already appends a late cell that rewrites the final 25
   by formula; adding FI there would double-count the same molecules and make both audits uninterpretable. Build FI
   from `kaggle/vt509-nist` (whose frozen blob is identical to the formula variant's — sha `d1e757c2…`).

## 6. Reading the audit (`fi_audit.json`, written in the pipeline root next to `submission.csv`)

```
status            "installed" | "dry" | "off" | "error"
n_accepted        molecules whose formula was established at <5 ppm with full spectrum agreement
n_mates           total same-formula structures held (after removing each duplicate's own structure)
n_pack_dropped    structures rejected at pack time (unparseable, standardised to a different formula, or a 20 ppm mass miss)
n_injected        rows actually appended to candidate lists (<= n_mates, capped by FI_N and FI_CAP_S)
n_top25           injected rows that survived into the final 25            <- new_recall_slots
n_top1            molecules whose rank 1 is an injected structure (it strictly outscored the incumbent leader)
molecules[mid]    {n_injected, n_top25, injected_top1, best_injected_rank, list_len}
errors[]          {where, ...}; empty on a clean run
```

`n_top25 > 0` with `n_top1 == 0` is the expected shape: the truth (if reached) is somewhere in ranks 2-25, which is
all the ranker can offer. `n_injected` much smaller than `n_mates` is normal: `FI_N` caps each molecule and the
Tanimoto pre-rank discards the far part of the isomer space.

The audit cannot tell you the *incumbent's* list under the same conditions, because it is produced in the same
process. Any pair of numbers you want as a delta requires the `FI_ON=0` run of the same notebook.

## 7. Rollback

Delete `kaggle/vt509-nist-fi/`. `kaggle/vt509-nist/` was never touched; its frozen blob is still pinned at
`d1e757c2…`.
