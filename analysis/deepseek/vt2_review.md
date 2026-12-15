# VT2 review — `kaggle/p514-vt2-cpu/casmi26-p514-vt2.ipynb`

**Verdict: FIX NEEDED.** One blocking bug, and it is in the part the earlier review did not
exercise: the VT2 rewrite leaves the NEURAL rerank fingerprints (`d['nfp']`, `d['nfp_ok']`)
belonging to the **old** candidate list. With `VT_CFG['NEURAL']` set (it is set in this notebook,
3 scorers, `NFP = 40`), the rerank then either

* applies the old candidates' scores to the new positions (silent mis-ranking), or
* raises `ValueError: operands could not be broadcast ...` when the one-step list was shorter
  than 40 and VT2 grew it past 40 — which aborts the rerank for **every** molecule
  (`NEURAL RERANK FAILED: plain channel order kept`).

This hits exactly the molecules VT2 changes. Fix below. Everything else checks out: the embedded
payload is byte-identical to `patch_vt2.py`'s `VT2_SRC`, every code cell compiles, the wrapper
fails closed, and it is CPU-only. Two non-blocking caveats: the gate protects only
`n_window >= 4000` (not "molecules with a one-step hit"), and the per-molecule worst cost is
~160 s, not the 60 s the patch comment claims.

---

## Exact fix

In `analysis/deepseek/patch_vt2.py`, inside `VT2_SRC`, in the rewrite branch of `score_one`
(after `d['nb'] = ...`, before `return mid, d`), add:

```python
        if 'nfp' in d:                      # vt2: rerank fingerprints belong to the OLD list
            try:
                nf = int(c.get('NFP', 0))
                if nf and d['smiles']:
                    import vt_kit_features as kf
                    fps = np.zeros((min(nf, len(d['smiles'])), 2048), np.uint8); okf = []
                    for i, smi in enumerate(d['smiles'][:nf]):
                        try:
                            fps[i] = kf.structure(smi, 2048)[-1]; okf.append(1)
                        except Exception:
                            okf.append(0)
                    d['nfp'] = np.packbits(fps, axis=1); d['nfp_ok'] = okf
                else:
                    d.pop('nfp', None); d.pop('nfp_ok', None)
            except Exception:
                d.pop('nfp', None); d.pop('nfp_ok', None)
```

Then recompress `VT2_SRC` (zlib+base64) into the VT cell of **both** notebooks
`kaggle/p514-vt2-cpu/casmi26-p514-vt2.ipynb` (cell 28) and
`kaggle/p514-vt2/casmi26-p514-vt2.ipynb` (cell 27) — both carry the identical 7,746-char payload
and the same 3-scorer `VT_CFG`. Do not hand-edit the payload; rebuild from `VT2_SRC`.

Minimal fallback if you do not want the extra 40 fingerprints per changed molecule: replace the
block with `d.pop('nfp', None); d.pop('nfp_ok', None)`. `vt_runner` then gets `(None, None)` and
skips the neural rerank for those molecules only, keeping the plain VT2 order. Safe, but it
forfeits the 3-scorer rerank exactly where VT2 fires.

The fix is also worth a one-line hardening of the same branch: build the six parallel lists in
temporaries and assign them only after all six exist, so a mid-rewrite exception cannot return a
half-rewritten record (today the only raisable step is `d['nb']`'s `float(...)`, so this is
low risk, not the blocker).

---

## 1. The embedded payload equals `VT2_SRC`

The VT cell contains one zlib+base64 literal (`_vt2_src = _vt2z.decompress(base64.b64decode('eNq…'))`),
3,860 base64 chars, decompressing to **7,746 chars / 200 lines**:

| notebook | cell | chars | lines | `== patch_vt2.VT2_SRC` |
|---|---|---|---|---|
| `p514-vt2-cpu` | 28 | 7,746 | 200 | **True** (byte-exact, `\n` included) |
| `p514-vt2` (GPU sibling) | 27 | 7,746 | 200 | **True** |

The cell writes the four `_VT_FILES` as plain text (no base64 here), then appends `_vt2_src` to
`vdir/vt_core.py`, then `sys.path.insert(0, vdir)` + `import vt_core` — so the rebinding of
`init_worker` / `score_one` is in effect before `vt_runner` starts and before the fork pool is
built. The four plain-text files are **byte-identical** to the a511 base64 payload
(`vt_core.py` 17,950 B, `vt_runner.py` 14,886 B, `vt_kit_features.py` 2,356 B,
`vt_kit_model.py` 1,577 B), so the appended code targets the exact module it was written against.

## 2. Every code cell compiles

31 cells, 27 code. `ast.parse` on all 27: **0 failures**. `p514 vt_core.py + VT2_SRC` compiles
(25,696 chars). The notebook JSON loads cleanly.

## 3. Fail-closed and the VT time budget

Fail-closed: tested against the **decoded p514 payload** (not the patch import):

| test | result |
|---|---|
| gate closed (`n_window = 10,000`) | same record object, no `vt2_*` keys |
| pool index missing | `[vt2] failed … RuntimeError('vt2 pool index missing')`, original record untouched |
| original `score_one` raises | exception propagates to `score_one_safe` → `(mid, None)`; runner keeps that molecule's pipeline list |
| deadline already passed | 0 products, 0.07 s |
| `VT2_MAX_ROWS = 5` | 5 products |
| pool index build | 710,701 rows, 0.2 s per worker |

Cost, measured here (one core, `py -3.14`; generation to the 60 s deadline, then the wrapper's
own fingerprint/K-cut scoring loop):

| molecule | rows | generation | fingerprint | scoring total |
|---|---|---|---|---|
| synthetic 379.099 | 20,000 (cap) | 51.9 s | 5.28 ms/row → 105.6 s | **157.6 s** |
| `gnps:CAITUXPUHRQZLS` 262.1797 | 2,886 | 17.7 s | 4.01 ms/row → 11.6 s | 29.3 s |
| `enveda-np-examples:AQCHWTWZEMGIFD` 365.061 | 16,853 | 31.8 s | 3.33 ms/row → 56.2 s | 88.0 s |

K=50 cut: 50 `score_key` calls, 0.6–0.7 s (pool-key hits 0, duplicate keys 0 on the tested rows),
so the key loop is not the risk; the fingerprint loop is.

**`VT2_MAX_S = 60` caps generation only.** The scoring loop that follows has no time check — only
the 20,000-row cap. So the hard per-molecule ceiling is ~160 s, not the ~114 s used in
`vt2_patch.md` (which assumed 2.7 ms/row; measured 3.3–5.3 ms/row here).

Does it exceed `VT_CFG['BUDGET_S'] = 6000`? Not materially: `vt_runner` enforces it with
`it.next(timeout=max(1, min(STALL, BUDGET - elapsed)))`, then `P.terminate()` and keeps the
finished molecules; the caller keeps the pipeline list for the rest, and the cell has a session
guard `min(6000, 8.75 h - elapsed - 900 s)`. The only overrun is the tail of one in-flight task
(≤ ~160 s) plus pool join. But the budget can be **consumed**, and the failure mode is that the
unfinished tail loses the VT channel entirely — including the base one-step contribution that
would have finished without VT2.

The 62 % trigger share is from 13 panel molecules; the VT tier dataset is not in the repo, so it
cannot be re-measured on the real 400 test molecules here. At the measured cost,
248 × (41.8 + 39) / 4 ≈ 5.0 ks ≈ 16 % margin (the patch doc claims 24 %); at a 75 % trigger share
the overlay reaches ~6.1 ks and starts dropping the tail. On a slower Kaggle CPU than this host
the margin is thinner still. Not a hard failure, but the "fits with 24 % margin" statement is
optimistic.

## 4. Molecules with a strong one-step VT hit

Only `n_window >= 4000` is protected: the wrapper returns the **same object** before touching
anything. Below 4000 it always re-scores the union and may rewrite the record. The gate is window
size, not hit strength — the patch doc's own evidence says window size does not track miss-ness —
so a molecule whose one-step list already contains the truth can be changed if it has a thin
window.

Within the rewrite, the original candidates keep their **relative order** (they are already
descending; the sort is stable), but they are not protected from being outranked by a product and
evicted at the K=50 boundary. In the contract run with 20,000 products and a random `z`, all 3
synthetic originals were evicted (illustrative: the random-`z` product scores are not
production-realistic; tier rows also carry `W_LP = 0.25 × lp` while products carry `prior = 0`,
which mildly protects them). A one-step hit that would have been the channel's rank-1 insert can
still lose that slot to a higher-scoring product, because `merge` compares the product with the
*pipeline* answer, not with the one-step candidate.

So the answer to "any molecule with a strong one-step VT hit is unchanged" is **no, not in
general**: only `n_window >= 4000` molecules are guaranteed unchanged. If that invariant is
required, add a guard (e.g. skip VT2 when `len(d['smiles']) >= kmax`, or when the top
`z = (fz - mu)/sd` is above a calibrated threshold); otherwise accept and measure it. This is a
design boundary, not the blocker.

## 5. CPU only

`VT2_SRC` imports `numpy`, `pandas`, `casmi.derive` and `rdkit` only; no `torch`, `cuda`, `device`
or `half` anywhere in the payload. The generation and fingerprint/K-cut paths were run to
completion on this GPU-less host. (The notebook's other cells still use torch/CUDA where their
own code does; that is untouched by VT2.)

---

## Blocking bug in detail (stale `nfp`)

`vt_core.score_one` computes `out['nfp']/out['nfp_ok']` from `out['smiles'][:NFP]` at the end.
The VT2 wrapper calls it, then replaces `d['smiles']` with the re-scored union, but never
recomputes those two fields. `vt_runner` line 175 extracts them:

```python
NF = {m: (d.pop('nfp', None), d.pop('nfp_ok', None)) for m, d in res.items()}
```

and the NEURAL block builds `F` from them and calls `vc.neural_rerank(d, scores, wts, 40)`, whose
scores are therefore indexed to the old list:

* old list 20, new list 50 → `comb` (40) += `zs(sc[:40])` (20) → `ValueError`; the block's
  `try/except` prints `NEURAL RERANK FAILED: plain channel order kept` and **all** molecules lose
  the rerank.
* old list 50, new list 50 → no error; the score vector is misaligned. Reproduced with a
  monotone score vector: the rerank returned `['c39','c38','c37','c36','c35']` for a list whose
  first five were `c0..c4`, i.e. the stale term inverted the order.

Both cases only arise when a product enters the first 40 — the case VT2 exists for. This is why
the verdict is FIX NEEDED rather than SAFE.

## Files

* `analysis/deepseek/work/vt2_review/p514_vt2_decoded.py` — the decoded p514 payload.
* `analysis/deepseek/work/vt2_review/p514_cell28.py`, `p514_vt_core.py`, `p514_vt_runner.py` — extracted cell/files.
* `analysis/deepseek/_rv514_check.py` — payload equality, all-cell compile, `_VT_FILES` comparison.
* `analysis/deepseek/_rv514_contract.py` — fail-closed / gate / cap / deadline tests.
* `analysis/deepseek/_rv514_cost.py` — generation vs fingerprint cost split.
* `analysis/deepseek/_rv514_cut.py` — K=50 key-cut cost.
* `analysis/deepseek/_rv514_neuralbug.py` — the stale-`nfp` reproductions (broadcast error and misalignment).
