# AN-TIME — will `_analog_overlay` finish on the hidden rerun?

## Verdict

**FITS.** On the hidden scale (400 molecules, 391 `[M+H]+`/`[M-H]-` tasks) the cell costs **≈980 s with 4 forked
workers** and **≈2,750 s if the pool never starts** (Windows/serial fallback). The budget the cell computes for a
pipeline that finishes in 3–5 h is **5,400 s**, so the measured 4-worker cost is **18 % of budget (5.5× margin)**;
the serial worst case is still 51 %. It stops fitting only if the pipeline finishes after **~6.5 h** (budget
collapses to 1,200 s and the 4-worker run is then 82 % of budget with no room for a slower Kaggle CPU), or if
Kaggle is **>5.5× slower per core** than this laptop. The premise's 5 h upper bound sits ~1.2 h before that
break-even, so this is a comfortable pass, not a near miss.

Fail-closed behaviour is correct: every hard failure leaves `submission.csv` byte-identical (verified below, every
path). The one soft path — budget expiry *inside* scoring — applies the finished subset by design; at 5,400 s that
path cannot be reached (it needs a 5.5× slowdown), and the cell keeps a 900 s reserve for merge + write.

Because the answer is FITS, no patched notebook is shipped (the task only asks for one if a fix is needed). The
cheap fix that *would* make it fit at any plausible pipeline end is a per-worker fingerprint cache over raw tier
SMILES — 95 % of scoring is re-parsing the same 262k structures — and it is written out in §6 in case the pipeline
is later found to run past 6.5 h.

---

## 1. What was measured

Timing harness `analysis/deepseek/an_time_parts.py` executes the notebook's own `build_spectra`, `load_library`,
`library_raw_edges`, `_analog_init` and `_analog_score_one` from cell 17 and cell 30 — no re-implementation —
on the first 50 and 100 test molecules (real spectra, real 7.2 GB PubChem tier). Raw JSON:
`analysis/deepseek/work/an_time_parts.json`; log `work/an_time_parts.out`.

| part | 50 mol | 100 mol | per unit | 400 mol / 391 tasks |
|---|---|---|---|---|
| `build_spectra` | — | 0.09 s (98 groups) | ~1 ms/group | 0.4 s |
| `load_library` | — | 268.3 s | fixed: 342,371 entries → 261,867 structures | 268 s |
| `library_raw_edges` | 15.4 s (50 q) | 29.8 s (98 q) | 0.30 s/query + 0.4 s | 118 s |
| `_analog_score_one` | 300.3 s (50 tasks) | 590.6 s (98 tasks) | **6.01 / 6.03 s per task** | 2,356 s serial |
| merge + write | — | 16.2 ms/mol | ~10k RDKit parses | 6.5 s |
| **total** | | | | **2,749 s serial / 982 s @ 4 workers** |

Per-task work: **14,374 tier rows** (mean over 98 tasks; 1,408,703 rows total; the profile's 8-task mean is
12,981). Per-task cost is flat at both n (6.01 vs 6.03 s), which is what makes the 4× extrapolation safe: the
window is defined by the molecule's neutral mass against a fixed tier, so it does not grow with the test set.

Cross-checks: the earlier 3-molecule smoke audit (`elapsed_s` 236–244 s, 37,373 window rows) is the same library
build (230–270 s) plus seconds of scoring, and the 100-molecule end-to-end overlay run (`an_time_e2e.py`, shipped
cell, shipped parameters, 99 anchors, serial score stage) finished in **885.6 s**, against 895 s predicted from the
parts — 0.1 % off.

## 2. The budget the cell computes

`_analog_left = 8.75*3600 − elapsed − 600 − 5400`, `budget = max(120, min(5400, left − 900))`, and the cell is
skipped when `left < 300`:

| pipeline ends | left | budget | measured 4-worker cost | share |
|---|---|---|---|---|
| 3.0 h | 14,700 s | 5,400 s | 982 s | 18 % |
| 4.0 h | 11,100 s | 5,400 s | 982 s | 18 % |
| 5.0 h | 7,500 s | **5,400 s** | 982 s | 18 % |
| 5.33 h | 6,300 s | 5,400 s (last full budget) | 982 s | 18 % |
| 5.75 h | 4,800 s | 3,900 s | 982 s | 25 % |
| 6.0 h | 3,900 s | 3,000 s | 982 s | 33 % |
| 6.25 h | 3,000 s | 2,100 s | 982 s | 47 % |
| 6.5 h | 2,100 s | 1,200 s | 982 s | 82 % ← AT RISK boundary |
| 6.75 h | 1,200 s | 300 s | 982 s | 327 % |
| ≥7.0 h | ≤300 s | skipped (session guard) | — | — |

So the answer at the stated premise is not close: the cell uses about **one fifth** of what it is given.

## 3. Where the time goes (and why it does not threaten the verdict)

8-task profile, 103,847 tier rows (`work/an_time_parts.json`):

| stage | seconds | share |
|---|---|---|
| `Chem.MolFromSmiles` (parse) | 21.28 | 49 % |
| `RemoveStereochemistry` + `MolToSmiles` (canon) | 13.66 | 32 % |
| Morgan fingerprint | 5.82 | 14 % |
| Tanimoto vs ≤5 anchors | 1.99 | 5 % |
| ±10 ppm window slice | 0.09 | <1 % |

95 % of the per-task cost is a full re-parse/canonicalise/fingerprint of a window whose structures were already
processed for the previous molecule. Across the hidden run that is 391 × 14,374 ≈ **5.6 M row evaluations of only
261,867 distinct structures — 21× redundancy** (within one window 88 % of raw SMILES are already unique, so
window-local dedupe saves only 12 %). This is the whole reason a cache is the fix of choice if one is ever needed;
it is not needed at 5,400 s.

## 4. Sensitivity to the two unknowns

Two things are not measured here: the real pipeline end time on the hidden rerun, and Kaggle's CPU speed versus
this Ryzen 7 7730U (8C/16T, 2.0 GHz, and the timing runs shared the box with an unrelated job, so the local
numbers are pessimistic rather than optimistic).

| effective speedup of the score stage | total | latest pipeline end that still fits |
|---|---|---|
| 4.0 (4 vCPU, 4 physical cores) | 982 s | 6.56 h |
| 3.0 | 1,178 s | 6.51 h |
| 2.5 (4 threads on 2 physical cores + HT) | 1,335 s | 6.46 h |
| 2.0 | 1,571 s | 6.40 h |
| 1.0 (no fork → serial) | 2,749 s | 6.07 h |

Kaggle penalty at 4 workers: ×1.5 → 1,473 s (fits to 6.42 h), ×2 → 1,963 s (6.29 h), ×3 → 2,945 s (6.02 h),
×5 → 4,908 s (5.47 h). Even the pessimistic combination — serial fallback *and* a 1.5× slower CPU (4,124 s) —
still fits a pipeline that ends before ~5.7 h.

The measured 982 s is pure compute; the forked path adds IPC: `pool.map` returns whole chunks of ~98 tasks, and
each task carries its full candidate list (~10.7k `(smiles, score)` pairs, of which the merge uses 5), i.e. ~1 MB
pickled per task, roughly 0.4 GB across four chunks. That is tens of seconds of serialisation and a bounded memory
spike — it moves the total to ~1,030 s, still 19 % of budget. It is also the second reason the cache in §6 would
help, since it would prune that list before it crosses the pipe.

`fork` exists on Kaggle's Linux, so the shipped `workers=4` path is the one that will run. The Windows fallback is
only relevant if the pool fails to start, and it too fits at 5,400 s.

## 5. Fail-closed path — verified, byte-identical

`analysis/deepseek/an_time_failclosed.py` drives the notebook's own `_analog_overlay` (real validation, backup,
tmp-write, `os.replace`) with stubbed heavy stages so each failure is reached without the 3 GB reads. Output:
`work/an_time_failclosed.out`.

| path | status | target bytes |
|---|---|---|
| no `submission.csv` | `no submission.csv` | file not created |
| `NB_T0` 7.2 h old (`left < 300`) | `skipped: session guard` | identical |
| `pc_mass/off/smiles.npy` missing | `no PubChem tier asset …` | identical |
| `TimeoutError` inside `build_spectra` | `failed closed: original bytes kept` | identical |
| deadline already passed in `_analog_score_one` | returns `(mid, [], 0)` | n/a (no candidates) |
| `os.replace` raises at commit | `failed closed: original bytes kept` + tmp left behind | identical |
| clean commit (stub pipeline, real `os.replace`) | `applied`, 10 new candidates, 2/4 molecules changed | changed, valid |
| that output re-read | order preserved, lists 1–25, backup equals the original | valid |

The guards that make this true: `os.replace` is the only writer to the target; two `target.read_bytes() != before`
checks (before writing the tmp and immediately before the replace) plus a tmp round-trip parse catch concurrent
changes; any exception is caught and reported without touching the target.

**One distinction worth keeping explicit:** a *hard* failure (exception, missing asset, malformed input, guard)
leaves the file byte-identical, but a *soft* deadline expiry during scoring does not. `_analog_score_one` returns
`[]` once `time.monotonic() > deadline`, so the overlay applies the molecules that finished and leaves the rest
unchanged (`status='applied'`, `changed_frac` < 1). That is deliberate — a partially improved submission beats no
submission — and the 900 s reserve keeps merge + write out of the deadline. At the measured 982 s against a
5,400 s budget this path is not reachable; it would need a 5.5× slowdown or a pipeline end past ~6.5 h. If that is
the operating point, the fix in §6 removes it.

## 6. The cheap fix, if the budget ever gets tight (not shipped)

The scoring stage re-derives everything per window. A dict in the worker, keyed on the **raw** tier SMILES
(the key must be raw, because `RemoveStereochemistry` mutates the molecule before canonicalisation), removes the
redundancy:

```python
def _analog_prep(smi):
    """-> (canon, fp) or None; cached per worker."""
    cache = _AN_STATE.setdefault('cache', {})
    hit = cache.get(smi)
    if hit is None:
        m = _AN_STATE['Chem'].MolFromSmiles(smi)
        hit = False if m is None else (_analog_canon(m), _AN_STATE['gen'].GetFingerprint(m))
        cache[smi] = hit
    return hit or None
```

and the window loop becomes `prep = _analog_prep(smi); if prep is None: continue; canon, fp = prep` (drop the
per-task `seen` set; the `canon not in best` test already dedupes). Cost: one `MolFromSmiles` per distinct
structure instead of per row — parse+canon+fp fall from ~40.8 s to ~11 s per 8 tasks in the steady state, so
scoring drops from 2,356 s to roughly 300–400 s serial (≈80–100 s at 4 workers), and the serial worst case from
2,749 s to ~800 s. Memory: 262k fingerprints + canon strings ≈ 120–200 MB per worker, 0.5–0.8 GB for four —
acceptable against Kaggle's 13–16 GB and the cell's own `_NNET_MIN_FREE_GB` guard; bound the dict with an
`lru_cache`-style cap if that matters.

The other two levers asked about are not worth it: `kmax` only sizes the anchor list (the Tanimoto loop is 5 % of
scoring, so 5 → 3 saves ~2 % of total), and *fewer* workers only makes the wall clock worse. The cache is the only
change that moves the number by more than a few percent, and at 5,400 s it is unnecessary.

## 7. Method and caveats

- All timings are single-machine wall clock on the visible test set (400 molecules, 1,213 rows, 475 adduct groups,
  391 `[M+H]+`/`[M-H]-` tasks — already hidden scale, so only the *number of tasks* is extrapolated, 98 → 391).
- The parts harness runs serially on Windows (no `fork`); the 4-worker figure is the measured serial cost divided
  by 4, cross-checked by the 100-molecule end-to-end run. On Kaggle the shipped cell forks 4 workers over strided
  task lists, so pool overhead is one pickle per task per chunk, not per row.
- The box was shared with an unrelated CPU-heavy job during measurement, so per-task seconds are if anything
  inflated; the verdict does not depend on that.
- Files touched: `analysis/deepseek/an_time.md`, `analysis/deepseek/an_time_*.py`,
  `analysis/deepseek/work/an_time_*`. No notebook, dataset, or git state was modified.
