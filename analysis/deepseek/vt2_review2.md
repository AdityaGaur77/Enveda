# VT2 re-review — `kaggle/p514-vt2/casmi26-p514-vt2.ipynb` cell 27 (nfp fix)

**Verdict: SAFE.** The re-embedded payload is byte-identical to the new `VT2_SRC`, cell 27 compiles,
and the added `nfp` block reproduces the base `vt_core.score_one` format exactly: `nfp` rows =
`min(NFP, len(smiles))`, `nfp_ok` the same length, `packbits(..., axis=1)` → `(rows, 256)`, and
`unpackbits[:, :2048]` → `(rows, 2048)` with row *i* being the fingerprint of `smiles[i]`. The
runner's `neural_rerank` path was exercised at both the short-list (3→9) and production (50
candidates, 40 rows) shapes: no broadcast error, `sn` length correct, score/candidate alignment
correct. No remaining blocking bug in this notebook.

One out-of-scope hazard below (the CPU notebook was not re-embedded). The non-blocking cost/gate
caveats from `vt2_review.md` are unchanged.

---

## 1. Payload equality

Decoded exactly as the cell does (`zlib.decompress(base64.b64decode(literal)).decode('utf-8')`) from
the single literal in cell 27:

| | value |
|---|---|
| base64 literal | 4,156 chars |
| decoded | **8,386 chars / 212 lines** |
| `== patch_vt2.VT2_SRC` | **True** (byte-exact, leading `\n` included) |

Diff against the pre-fix payload (saved as `work/vt2_review/p514_vt2_decoded.py`): **12 added lines,
no other change** — exactly the `if 'nfp' in d:` block after `d['nb'] = ...`:

```
+        if 'nfp' in d:  # vt2: rerank fingerprints must match the NEW list
+            d.pop('nfp', None); d.pop('nfp_ok', None)
+            nf = int(c.get('NFP', 0))
+            if nf and d['smiles']:
+                import vt_kit_features as kf
+                fps = np.zeros((min(nf, len(d['smiles'])), 2048), np.uint8); okf = []
+                for i, smi in enumerate(d['smiles'][:nf]):
+                    try:
+                        fps[i] = kf.structure(smi, 2048)[-1]; okf.append(1)
+                    except Exception:
+                        okf.append(0)
+                d['nfp'] = np.packbits(fps, axis=1); d['nfp_ok'] = okf
```

The cell still appends the decoded source to `vdir/vt_core.py` *after* writing the four plain-text
VT files and *before* `import vt_core` (write at char 44,088, `import vt_core` at 44,139), so the
rebound `score_one` is what the worker pool uses. The four `_VT_FILES` are still byte-identical to
the a511 base64 payload (17,950 / 14,886 / 2,356 / 1,577 B).

## 2. Cell 27 compiles

30 cells, 26 code: `ast.parse` **0 failures**. `cell-27 vt_core.py + new VT2_SRC` compiles
(26,336 chars). The notebook JSON loads cleanly; the cell still has `VT_CFG` and the
`[vt2] molecules= rows= seconds=` log.

## 3. The `nfp` block matches the base format

Code: identical to `vt_core.score_one`'s block apart from the indentation and `out` → `d`
(`fps = np.zeros((min(nf, len(...)), 2048), np.uint8)`, same loop, same `packbits`, same
`okf` list). Checked dynamically by executing the **decoded cell-27 payload** with a base-format
record (`nfp`/`nfp_ok` built exactly as the base builds them) and a stubbed generator:

| case | result |
|---|---|
| before rewrite (base record) | `nfp` 3×256, `nfp_ok` 3, smiles 3 |
| rewrite with 6 products → 9 candidates | `nfp` **9×256**, `nfp_ok` **9**, `unpackbits[:, :2048]` **(9, 2048)** |
| row alignment | row *i* == `kf.structure(smiles[i], 2048)[-1]` for all rows |
| `neural_rerank(d, [9 scores], …, 40)` | OK, `sn` length 9 |
| production shape: 50 products → 50 candidates | `nfp` **40×256**, `nfp_ok` **40**, unpack **(40, 2048)**, all rows match |
| `neural_rerank(d, [40 scores], …, 40)` | OK, `sn` length 40 (n = min(40, 50) = rows) |
| failure: `import vt_kit_features` raises | `[vt2] failed` logged; record returned with 9 rewritten smiles, `nfp`/`nfp_ok` **absent** |

This is exactly what `vt_runner` expects: `NF = (nfp, nfp_ok)` → `unpackbits(fpk, axis=1)[:, :2048]`
→ scores per row → `neural_rerank` uses the first `n = min(NEURAL_K, len(d['smiles']))` candidates,
and `n == rows` by construction. The previous two failure modes are gone:

* old<40 → new≥40 no longer broadcasts `(40,)` against the old row count;
* the score vector is no longer indexed to the old list.

Fail-safe: the two keys are popped **before** the recompute, and the recompute sits inside the
outer `try/except`, so any failure returns the rewritten record **without** `nfp`/`nfp_ok`; the
runner then gets `(None, None)` and skips the rerank for that molecule only (`fpk is None` →
`continue`). Verified by injecting `None` into `sys.modules['vt_kit_features']` so the import
raises: the record came back with the 9 rewritten smiles, both keys absent, and `[vt2] failed`
logged. No stale-fingerprint path remains.

## 4. Remaining blocking bugs

**None in the reviewed notebook.** The only paths that can still skip/decline the rerank are the
intended ones (`nfp` absent, not a dict, no record, fewer than 2 usable fingerprints).

**Out of scope, but a real hazard:** `kaggle/p514-vt2-cpu/casmi26-p514-vt2.ipynb` cell 28 still
carries the **old** 7,746-char payload (checked: `== new VT2_SRC` False, nfp fix absent). If that
notebook is also a submission candidate, re-embed the new payload there too; otherwise the fix only
applies to the GPU notebook.

Non-blocking, carried over from `vt2_review.md` (not changed by this fix):

* `VT2_MAX_S = 60` still caps generation only; the 20,000-row scoring loop is time-unbounded
  (measured ~160 s per molecule worst case). The runner still enforces `BUDGET_S` and drops the
  tail, so this is a cost/coverage risk, not a correctness one.
* The gate protects only `n_window >= 4000`; it does not test whether the one-step list already
  holds a hit.
* The 62 % trigger share (and its ~16 % measured budget margin) is still from 13 panel molecules;
  the VT tier is not local, so it cannot be re-measured on the 400 test molecules here.
* The notebook is 1,002,486 B = **95.6 %** of a 1 MiB limit (the fix added ~640 source chars).

## Files

* `analysis/deepseek/work/vt2_review/p514_gpu_vt2_decoded.py` — the decoded cell-27 payload.
* `analysis/deepseek/_rv2_decode.py` — decode/equality/all-cell compile/`_VT_FILES` comparison.
* `analysis/deepseek/_rv2_nfp.py` — base-format, row-alignment and rerank checks (3→9 case).
* `analysis/deepseek/_rv2_prod.py` — production shape (50 candidates → 40 `nfp` rows).
* `analysis/deepseek/_rv2_fail.py` — failure-path check (import error → keys absent, rerank skipped).
* `analysis/deepseek/_rv2_diff.py` — old vs new payload diff (12 added lines only).
* `analysis/deepseek/_rv2_order.py` — append-before-import check.
