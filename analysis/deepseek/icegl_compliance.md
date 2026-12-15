# ICEBERG / GLACIER checkpoint compliance audit

**Verdict first.** All three forward-model checkpoints that the public 0.514 notebooks and our
`kaggle/a511-nist` can reach are **NOT NIST**:

| checkpoint | file (ext/) | bytes | sha256 | training data | verdict | proves it |
|---|---|---:|---|---|---|---|
| ICEBERG generator | `ext/ahmedberatozer__casmi26-iceberg/ckpt/gen.pt` | 14,561,244 | `deef0451…db49bea` | MassSpecGym `msg_all` | **NOT NIST** | `ext/ahmedberatozer__casmi26-iceberg/LICENSE-NOTICE.txt:6-7`; `MANIFEST.json:3`; embedded `source` string |
| ICEBERG intensity | `ext/ahmedberatozer__casmi26-iceberg/ckpt/inten.pt` | 13,793,037 | `c49e330e…89d55068` | MassSpecGym `msg_all` | **NOT NIST** | same notice, `:6-7`; `MANIFEST.json:3`; embedded `source` string |
| GLACIER joint | `ext/ahmedberatozer__casmi26-glacier/ckpt/glacier.pt` | 60,531,887 | `9192e4c2…b397a12` | MassSpecGym (upstream `best.ckpt`) | **NOT NIST** | `ext/ahmedberatozer__casmi26-glacier/LICENSE-NOTICE.txt:6-9`; `MANIFEST.json:3-4`; embedded `source` string |

No ICEBERG or GLACIER weight in this workspace is NIST-derived. The only NIST items anywhere near these
pipelines are *spectra rows* used by the extlib stage, not weights — listed in §6, and already excluded by the
notebooks' own `EXTLIB_NIST_CLEAN = True` switch.

The host rule this is measured against (`HANDOFF.md:1453`, verbatim): "host says NIST is NOT permitted (data and
derivatives, incl. weights); final solution must be reproducible." The host separately ruled
(`HANDOFF.md:1488`): "Forum 11-24: host says MassSpecGym-trained ICEBERG/GLACIER are allowed (761105)." The
permission therefore does not depend on this audit; the audit is here to confirm the permission is what the
weights actually are.

---

## 1. Where the checkpoints are reached

Two independent code paths exist.

**Path A — dataset glob + `gl_fuse.run_gl` / `ice_fuse.run_ice` (all p514 notebooks).**
The cell finds the packages by name under `/kaggle/input` and then calls the runners:

- `kaggle/p514-kz/casmi26-p514-kz.ipynb`, cell 29, source lines 191-197:
  ```python
  _gl_hits  = sorted([p for p in Path('/kaggle/input').rglob('gl_runner.py') if 'glacier' in str(p).lower()], key=lambda p: len(str(p)))
  _ice_hits = sorted([p for p in Path('/kaggle/input').rglob('fuse.py')      if 'iceberg' in str(p).lower()], key=lambda p: len(str(p)))
  if not (_gl_hits and _ice_hits and len(_sub_df) > 0):
      _FW['status'] = 'simulator packages not attached: submission unchanged'
  ```
  then `_ice_fuse.run_ice(...)` at cell 29 line 240 and `_gl_fuse.run_gl(...)` at line 244, and
  `_gl_fuse.rerank_multi(...)` at line 268.

**Path B — the embedded frozen 0.465 notebook (all 26 `kaggle/a511-nist*` notebooks).**
`FROZEN_B64` is decoded to `frozen_0465.ipynb` and executed cell by cell
(`kaggle/a511-nist/casmi26-a511-nist.ipynb`, cell 12 = `FROZEN_B64`, cell 13 = stage machinery with
`41: 'GLACIER + ICEBERG forward models'`). The decoded copy is `analysis/deepseek/frozen_decoded.py`; its
cell 41 lines 59 and 116 are:

```python
ICE_PKG = os.path.dirname(find('casmi26-iceberg/**/ice_runner.py'))    # cell 41 L59
GL_PKG  = os.path.dirname(find('casmi26-glacier/**/gl_runner.py'))     # cell 41 L116
```

`find()` is `glob('/kaggle/input/**/<pattern>', recursive=True)` (cell 26 L17-21).

**Every notebook that contains one of those two call sites (46 audited):**

| group | notebooks | hits the checkpoints via |
|---|---|---|
| `kaggle/p514-*` (12) | ac, ac-cpu, dedup, dedup-cpu, gl065, gl065-cpu, kz, kz-cpu, top40, top40-cpu, vt2, vt2-cpu | Path A (cell 29) |
| `ref_notebooks/p514/*` (6) | casmi-e120-verbatim-aditya-0514-icegl, casmi26-0-514-exp355-ice-gl-guarded-h1n1, casmi26-0-514-what-moved-the-board-78-arms, casmi26-exp365-parent512-icegl065-r1lock, casmi26-exp367-0514-top40-lam06, casmi26-exp369-0514-nlcr1-gl065 | Path A |
| `kaggle/a511-nist*` (26) | a511-nist and its 25 variants (alt064, csp, dedup, ext2, ext2f85, ext2f88n, ext2f88n-cpu, ext2t72, fill68, flat3, flat3-cpu, graftun3, graftun3-cpu, keep1off, nofill, notier2, s3, t85fn, t85fn-cpu, t88f, t88fn, t88fnd, t88fnd-cpu, t90fn, t90fn-cpu) | Path B (embedded frozen cell 41), resolving through the v4g mount |
| `kaggle/base_v29` (1) | casmi26-base-v29 (v29 lineage, 0.415) | Path A variant: same `find()` + `run_ice`/`run_gl` in a single cell 15 (lines 6, 51, 68) |
| decoded reference (1) | `analysis/deepseek/frozen_decoded.py` | Path B, the real source |

Per-notebook cell/line detail: `analysis/deepseek/work/icegl_loadsites.txt` (46 `NOTEBOOK` blocks) and
`analysis/deepseek/work/icegl_embedded.txt` (recursive base64/zlib decode of every embedded notebook).

**Attachments — and the bundle that carries the same bytes to a511.** All 12 `kaggle/p514-*` kernels attach
both `ahmedberatozer/casmi26-glacier` and `ahmedberatozer/casmi26-iceberg`, *plus*
`dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`
(`analysis/deepseek/work/icegl_attach.txt`); `kaggle/base_v29` attaches the two `ahmedberatozer` packages only
(`analysis/deepseek/work/icegl_slugs.txt:31`). All 26 `kaggle/a511-nist*` attach none of the `ahmedberatozer`
slugs, only v4g (`kaggle/a511-nist/kernel-metadata.json:15-31`, slug at line 24; every variant checked in
`analysis/deepseek/work/icegl_a511_attach.txt`).

That bundle is not an empty wrapper: it ships its own `casmi26-iceberg/` and `casmi26-glacier/` subtrees,
checkpoints included. A mounted-input inventory produced by a real Kaggle run of `kaggle/nn480-ctrl` lists
every file under the five `V43_DATASET_SOURCES`, with digests:

| v4g path (under `/kaggle/input/datasets/dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets/`) | `kaggle/nn480-ctrl/out/v43_mounted_input_hashes.json` | matches `ext/` copy |
|---|---|---|
| `casmi26-iceberg/ckpt/gen.pt` (14,561,244 B) | line 353 `deef0451…db49bea` | **yes, full sha256** |
| `casmi26-iceberg/ckpt/inten.pt` (13,793,037 B) | line 359 `c49e330e…89d55068` | **yes, full sha256** |
| `casmi26-glacier/ckpt/glacier.pt` (60,531,887 B) | line 119 `ec42d203…b88788` (head 4 MiB + tail 4 MiB) | **yes, head/tail + size** |
| `casmi26-iceberg/{LICENSE-NOTICE.txt,MANIFEST.json,README.md}` | lines 335 / 341 / 347 | **yes, full sha256 of all three** |
| `casmi26-glacier/{LICENSE-NOTICE.txt,MANIFEST.json,README.md}` | lines 101 / 107 / 113 | **yes, full sha256 of all three** |

`analysis/deepseek/work/icegl_v4g_cmp.txt` records the recomputation. So `find()` can resolve to either mount
layout and land on identical bytes: in p514 both exist and the shortest path wins the `key=len` sort, in a511 only
the v4g path exists. The notices quoted in §3 are therefore the same files, not merely similar ones. The 4 MiB
head + 4 MiB tail digest is the scheme that notebook used for files over 32 MiB
(`research/kaggle_scan/txt/dmitriigluzdov_casmi-26-the-data-behind-spectra-to-structures.txt:2205-2215`).

Caveat: this is a snapshot of the dataset *version* that `ditygr/casmi26-nn480-ctrl` mounted
(`kaggle/nn480-ctrl/kernel-metadata.json:20`). Dataset owners can republish, so the check proves sameness for
that snapshot; the training-corpus evidence in §4 does not depend on it.

## 2. The lines that actually `torch.load` the weights

| file:line | code |
|---|---|
| `ext/ahmedberatozer__casmi26-iceberg/ice_runner.py:444-445` | `for cls, f in ((gen_model.FragGNN,'gen.pt'), (inten_model.IntenGNN,'inten.pt')): c = torch.load(os.path.join(pkg,'ckpt',f), map_location='cpu', weights_only=True)` |
| `ext/ahmedberatozer__casmi26-glacier/gl_runner.py:507` | `c = torch.load(ckpt or os.path.join(pkg,'ckpt','glacier.pt'), map_location='cpu', weights_only=True)` |

`weights_only=True` in both, so nothing is unpickled beyond tensors and hparams. That is also why the
training-corpus evidence had to be read from the file's own byte strings rather than by loading an object.

## 3. `ext/` provenance inventory (the local copies)

Three text files ship with each package and each names the corpus:

`ext/ahmedberatozer__casmi26-iceberg/LICENSE-NOTICE.txt`

```
6: - ckpt/gen.pt, ckpt/inten.pt : ICEBERG msg_all (MassSpecGym-trained) weights published with ms-pred (README
7:   "open-source MassSpecGym-trained weights"), re-saved as {hyper_parameters, state_dict} only (optimizer / trainer
8:   state dropped; tensors bit-identical).
```

`ext/ahmedberatozer__casmi26-iceberg/MANIFEST.json:3`

```
"model": "ICEBERG 2.1 (ms-pred, MassSpecGym msg_all checkpoint)",
```

`ext/ahmedberatozer__casmi26-glacier/LICENSE-NOTICE.txt`

```
6: - ckpt/glacier.pt : GLACIER weights published by the ms-pred authors as "open-source MassSpecGym-trained weights"
7:   (ms-pred README, link "GLACIER"; GLACIER_checkpoint.zip -> best.ckpt, sha256 5a47cecca707d3ab...). The download
8:   carries no separate license file; used under the ms-pred repository's MIT License (src/ms_pred/LICENSE), the same
9:   basis as the ICEBERG weights in casmi26-iceberg.
```

`ext/ahmedberatozer__casmi26-glacier/MANIFEST.json:3-4`

```
"model": "GLACIER (ms-pred glacier.JointModel, MassSpecGym checkpoint)",
"ckpt_source_sha256": "5a47cecca707d3abd5a49c7dbac99d100aa2a586d5d4f848f1e8e35140d7db11",
```

`ext/ahmedberatozer__casmi26-glacier/README.md:3` repeats it: "GLACIER (ms-pred `glacier.JointModel`,
MassSpecGym checkpoint)".

No file under `ext/` describes any of the three weights as NIST-trained, and no config or hparams under the three
packages names `NIST20`, `NPLIB1` or `CANOPUS`. The only `NPLIB1` strings under `ext/` belong to the separate
MS-GPT / MIST family (`work/icegl_ext_audit.txt:164-196`; `ext/msgpt/checkpoints/mist_nplib1.pt`), which is not
one of the two forward models audited here. The full text-provenance dump for every model package under `ext/` is
`analysis/deepseek/work/icegl_ext_audit.txt`.

**Local checkpoint copies (all byte-identical):**

| path | sha256 | note |
|---|---|---|
| `ext/ahmedberatozer__casmi26-iceberg/ckpt/gen.pt` | `deef0451…` | canonical |
| `ext/ahmedberatozer__casmi26-iceberg/ckpt/inten.pt` | `c49e330e…` | canonical |
| `ext/ahmedberatozer__casmi26-glacier/ckpt/glacier.pt` | `9192e4c2…` | canonical |
| `work/gpu_pack/glacier_ft2_clean/input/ahmedberatozer__casmi26-{glacier,iceberg}/ckpt/…` | same three | packaging copy for GPU runs |
| `work/gpu_pack/glacier_ft2_clean.zip` | container `e4a04d66…` | archive of the above |
| `work/gpu_pack/synth/glacier/ckpt/glacier.pt` | `9192e4c2…` | packaging copy |

`analysis/deepseek/work/icegl_copies.txt` lists 16 binary assets: the 3 canonical weights, 4 packaging copies,
1 archive, and 8 score JSONs (not weights). The bundle
`dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets` is not unpacked as a directory under `ext/`, but its
mounted file list and digests are on disk (`kaggle/nn480-ctrl/out/v43_mounted_input_hashes.json`), and the three
weights inside it hash-match the canonical copies above — see the table in §1 and
`analysis/deepseek/work/icegl_v4g_cmp.txt`.

## 4. Per-checkpoint evidence (and what would falsify the verdict)

### `gen.pt` — NOT NIST

- Weight file carries its own training-run tag, read without unpickling:
  `analysis/deepseek/work/icegl_ckpt_strings.txt:183`
  `ms-pred ICEBERG msg_all gen/best.ckpt (pytorch-lightning 1.6.5.post0)`
- Packager says the same thing in prose: `LICENSE-NOTICE.txt:6-7` ("ICEBERG msg_all (MassSpecGym-trained)").
- `MANIFEST.json:3` ("MassSpecGym msg_all checkpoint").
- Falsified if: `msg_all` in ms-pred is a NIST-inclusive corpus. It is not — ms-pred's README names
  MassSpecGym only, and MassSpecGym's own sources are MoNA / MassBank / GNPS
  (`EXPERIMENTS.md:277`: "MassSpecGym = MoNA/MassBank/GNPS").

### `inten.pt` — NOT NIST

- `analysis/deepseek/work/icegl_ckpt_strings.txt:551`:
  `ms-pred ICEBERG msg_all inten_contr/best.ckpt (pytorch-lightning 1.6.5.post0)`
- Same notice lines `:6-7`, same `MANIFEST.json:3`. Same falsifier.

### `glacier.pt` — NOT NIST

- `analysis/deepseek/work/icegl_ckpt_strings.txt:1719`:
  `ms-pred GLACIER MassSpecGym best.ckpt sha256 5a47cecca707d3abd5a49c7dbac99d100aa2a586d5d4f848f1e8e35140d7db11 (epoch 23, global_step 74352, pytorch-lightning 1.6.5)`
- `LICENSE-NOTICE.txt:6-9` with the upstream sha256, `MANIFEST.json:3-4`, `README.md:3`.
- Strongest of the three: the checkpoint itself names the corpus *and* the upstream artefact hash, so the
  re-saved file can be tied to the published ms-pred `GLACIER_checkpoint.zip` byte for byte at the source.

**Confidence and its limit.** High, but it is documentary, not a data-provenance proof of every record in
MassSpecGym. All three verdicts rest on (a) the redistributor's notice and manifest, (b) the run-name string
inside the weight file, and (c) the ms-pred README they cite; the three agree. What no local artefact can do is
enumerate MassSpecGym's spectra: `ext/massspecgym/MassSpecGym.tsv` is 262 MB with columns
`identifier mzs intensities smiles inchikey formula precursor_formula parent_mass precursor_mz adduct instrument_type collision_energy fold simulation_challenge`
and **no** library/source column, so it can neither demonstrate nor exclude a NIST record inside MassSpecGym.
That residual is covered by the host's explicit ruling (`HANDOFF.md:1488`), not by this audit.

The v4g bundle gives a third, independent check for all three: the copies it carries have been digested on
Kaggle (`kaggle/nn480-ctrl/out/v43_mounted_input_hashes.json`) and match the `ext/` copies byte for byte
(`analysis/deepseek/work/icegl_v4g_cmp.txt`: full sha256 for `gen.pt` / `inten.pt`, size + 4 MiB-head/tail
digest for `glacier.pt`, and full sha256 for all six notice/manifest/readme files). That closes the loop from
"the `ext/` bytes are MassSpecGym-trained" to "the bytes a511 loads are those bytes".

## 5. Do the checkpoints actually load at runtime?

| kernel | checkpoint source on the mount | behaviour |
|---|---|---|
| 12 × `kaggle/p514-*` | `ahmedberatozer/casmi26-{glacier,iceberg}` **and** v4g (which carries the same bytes) | load via Path A; the cell guards on the glob hits, `if not (_gl_hits and _ice_hits …) -> 'simulator packages not attached: submission unchanged'` (cell 29 L193-194) |
| `kaggle/a511-nist` (and 25 variants) | no `ahmedberatozer` slug, but v4g carries `casmi26-iceberg/ckpt/*.pt` and `casmi26-glacier/ckpt/glacier.pt` | Path B's `find()` resolves inside the v4g mount, so `ICE_PKG` / `GL_PKG` point at real packages and the checkpoint files exist. The frozen cell 41 still wraps each model in `try/except` (`CLAW_ICE_HEALTH = f'ICE FAILED: {e!r}'`, cell 41 L110-112; `GL FAILED` at L127-130); that is a fail-closed guard for a *missing* mount or a broken env, not a state this audit observed firing. |

So in both lineages the checkpoints are reachable and byte-identical; whether a given a511 run gets past its
environment checks (wheels, rdkit) is a separate matter from provenance. The a511 "nist" name refers to its
extlib filter (§6), not to which forward models it runs. The guard text stays relevant as a reproducibility note:
if v4g were republished without the `casmi26-iceberg` / `casmi26-glacier` subtrees, a511 would fall back to
ranker order and record `ICE FAILED` rather than fail loudly — a robustness risk, not a NIST risk.

## 6. NIST items that exist locally but are **not** these checkpoints

These are reported so the checkpoint verdict is not confused with the separate extlib question:

| file:line | text | reading |
|---|---|---|
| `ext/extlibA/BUILD.json:17` | `"gnps2:GNPS-NIST14-MATCHES": 117,` | **real NIST-derived spectra**: 117 rows, the known 117 (`HANDOFF.md:1459`) |
| `ext/extlib2/build_log.txt:14-15` | `MassBank release 2026.11 …/MassBank_NISTformat.msp` / `downloaded MassBank_NISTformat.msp: 142.8 MB` | file-format name only; this is the MassBank dump, not NIST data |
| `ext/pubchem_sources/sourcetable.json:10554-10577` | `"NIST Chemistry WebBook"`, `"NIST Mass Spectrometry Data Center"`, `"https://chemdata.nist.gov/"` | PubChem's own source-attribution table; names PubChem depositors, ships no NIST spectra |

The notebooks already act on the 117 rows: `kaggle/a511-nist/casmi26-a511-nist.ipynb` cell 3 line 55 sets
`EXTLIB_NIST_CLEAN = True  # Host rule 750330 compliance filter: drop NIST-derived rows when source_library exists`,
and the `*-nist` / `p505-nist` runs (`HANDOFF.md:1459,1465,1467`) measured the cost of dropping them at 0.000.
That 0.000 is an offline measurement carried over from those runs, not re-measured here; its leak status is
whatever those runs recorded (no test labels involved — the filter only drops library rows before retrieval), and
this audit does not rely on the number. None of that touches the three checkpoints.

## 7. How to reproduce this audit

```
py -3.14 analysis/deepseek/icegl_ckpt_strings.py   # -> work/icegl_ckpt_strings.txt   (hparams + source strings + sha256)
py -3.14 analysis/deepseek/icegl_ext_audit.py      # -> work/icegl_ext_audit.txt      (every provenance line under ext/)
py -3.14 analysis/deepseek/icegl_copies.py         # -> work/icegl_copies.txt         (sha256 of every checkpoint copy)
py -3.14 analysis/deepseek/icegl_loadsites.py      # -> work/icegl_loadsites.txt      (per-notebook load sites)
py -3.14 analysis/deepseek/icegl_embedded.py       # -> work/icegl_embedded.txt       (recursively decoded embedded notebooks)
py -3.14 analysis/deepseek/icegl_attach.py         # -> work/icegl_attach.txt         (dataset_sources per kernel)
py -3.14 analysis/deepseek/icegl_v4g_cmp.py         # -> work/icegl_v4g_cmp.txt         (ext/ vs v4g mounted digests)
py -3.14 analysis/deepseek/icegl_slugs.py          # -> work/icegl_slugs.txt          (which kernels attach which slug)
```

Scope: 45 notebook files + 1 decoded frozen source (46 targets), 3 checkpoints, 0 Kaggle calls, 0 network calls.
The v4g check reads a digest inventory already written by an earlier Kaggle run
(`kaggle/nn480-ctrl/out/v43_mounted_input_hashes.json`); it does not contact Kaggle. No performance numbers are
quoted in this report, so no offline measurement here needs a leak status; the only quantitative figures are file
sizes, sha256 digests, notebook counts and the 117 extlib rows. No timsTOF stratum arises — this is a provenance
audit, not a score comparison.

---

**10-line summary**

1. `gen.pt` — **NOT NIST** (MassSpecGym `msg_all`; `LICENSE-NOTICE.txt:6-7`, `MANIFEST.json:3`, embedded source string).
2. `inten.pt` — **NOT NIST** (same corpus; `LICENSE-NOTICE.txt:6-7`, embedded `inten_contr/best.ckpt` tag).
3. `glacier.pt` — **NOT NIST** (MassSpecGym; checkpoint carries its own upstream sha256 `5a47cecc…`, matching `MANIFEST.json:4`).
4. All three are loaded through exactly two runner lines: `ice_runner.py:444-445` and `gl_runner.py:507`, both `weights_only=True`.
5. 46 targets reach them: 12 `kaggle/p514-*`, 6 `ref_notebooks/p514/*`, 26 `kaggle/a511-nist*`, `kaggle/base_v29`, plus the decoded frozen source.
6. p514 attaches both simulator packages and the weights really run; a511 attaches the v4g bundle, whose own `casmi26-iceberg/` and `casmi26-glacier/` subtrees hash-match `ext/`, so it loads the same bytes — its `ICE FAILED` / `GL FAILED` path is a fail-closed guard, not what the mount shows.
7. The verdicts are documentary (packager notice + manifest + in-file run name); a raw scan of MassSpecGym cannot settle it, and the host ruling of 11-24 already permits MassSpecGym-trained ICEBERG/GLACIER.
8. The only genuine NIST data near these pipelines is the extlib set: 117 `gnps2:GNPS-NIST14-MATCHES` rows at `ext/extlibA/BUILD.json:17`, already switched off by `EXTLIB_NIST_CLEAN = True`.
9. `MassBank_NISTformat.msp` is a file-format name and the PubChem source table only lists NIST as a depositor — neither is NIST data.
10. Nothing in this audit changes a submission decision: no checkpoint is NIST-derived, and the one NIST item that exists was already excluded and measured at zero cost (offline, leak status as recorded in `HANDOFF.md:1459`, not re-measured here).
