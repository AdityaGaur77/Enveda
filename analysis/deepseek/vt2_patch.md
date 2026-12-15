# VT2 — two-step virtual derivatives for a thin one-step window

**Verdict: READY.**

The patch applies cleanly, the added code runs on CPU only, the fail-closed and log contracts are
tested, and the two-step generator recovers the truth on **10/12** measured one-step misses in
**13.3–60.0 s** of CPU per molecule. One thing in the brief is wrong and had to be replaced:

> *"for a molecule whose one-step window has NO row within the ppm window (or fewer than N rows)"* —
> **the one-step window is never empty.** Measured: 525 … 10,293 rows over the 13 panel molecules,
> median 2,601; and median 2,786 / max 7,040 on the real 12-molecule commit run
> (`analysis/negmode/work/casmi26-vt509-nist-npl05c.log`). The empty-window arm is dead code, so `N`
> carries the whole gate. That makes the gate a **cost knob, not a recall predictor**: window size does
> not track miss-ness (the 12 one-step misses have a 2,786 median window, the same as the tail), so
> tightening `N` throws away value roughly in proportion to the time it saves. `N` is set as wide as
> `BUDGET_S = 6000 s` allows, not wider.

---

## 1. What the VT channel is today

**Where.** Cell 53 of `kaggle/a511-nist/casmi26-a511-nist.ipynb`, header
`# ===== VIRTUAL NATURAL-PRODUCT TIER`. It writes the four base64 payloads (`vt_core.py`,
`vt_runner.py`, `vt_kit_features.py`, `vt_kit_model.py`) into `/kaggle/working/vt_channel`, does
`sys.path.insert(0, vdir)` + `import vt_core`, then shells out to
`vt_runner.py … str(os.cpu_count() or 4) …` and reads back a per-molecule JSON.

**How the window is built.** Not at inference. The one-step tier (dataset `casmi26-vt0`) is built
offline: every single-step derivative of every one of the 710,701 candidate-pool structures, taken from
`casmi.derive._TRANSFORMS` (46 reaction SMARTS with exact element-count deltas), mass-sorted, pool
structures removed, shipped as `vt_mass / vt_off / vt_smiles` plus `vt_npar` (how many pool parents
produce the row) and `vt_tfmask` (bit *t* = produced by rule *t*). At runtime
`vt_core.window(target)` takes the tier rows with `-3.0 <= (target - m)/m * 1e6 <= 4.6` (timsTOF
precursor error), and every row in it gets the full selected-bit fingerprint `f.z`.

**The K = 50 cut.** `s = (f.z - mu_window)/sd_window + W_TF * max_t logodds[t] + W_NP * ln(n_par)`
(+ `W_LP * lp`, and `W_LP = 0.25` in the deployed `VT_CFG`). Walk down `s`, compute the metric key
(`chem.score_key`, tautomer-canonical InChIKey-14), drop pool keys and duplicates, keep 50.

**The merge.** `VT_RULE = {'mode':'score','c':1.0,'c1':1.5,'pmin':1,'kmax':1,'strat':'notrestpos','fill':[3,8],'cmp1':True}`
— at most one channel candidate goes in front of the first pipeline answer it beats by `c = 1.0`
(`c1 = 1.5` for rank 1); afterwards the first up-to-8 new candidates not already above rank 3 take
ranks from 3.

**Budget.** `VT_CFG['BUDGET_S'] = 6000` for the whole overlay, `STALL_S` 900 s with no result =
terminate and keep what finished, workers = `os.cpu_count()`. Measured: 89 s for 12 molecules.

## 2. The patch

`analysis/deepseek/patch_vt2.py` defines `P_VT2 = [(old, new), ...]` in the `patch1130.py` style. It
cannot be a one-line `str.replace` inside the scoring loop, because that loop is inside the base64
`_VT_FILES['vt_core.py']` blob. Instead:

| pair | old | new |
|---|---|---|
| `P_VT2[0]` | the `for name, b64 in _VT_FILES.items(): … b64decode` write loop | same, then `_vt2_src = '…'; open(vdir/'vt_core.py', 'a').write(_vt2_src)` — a self-contained extension appended **before** `import vt_core` |
| `P_VT2[1]` | `nw = np.array([d['n_window'] for d in R.values()]); f = np.array(firsts)` | same, then the single `[vt2] molecules=<n> rows=<n> seconds=<s>` line |

The extension rebinds `init_worker` (adds a mass-sorted `(mass, smiles)` index of the pool parquet) and
`score_one` (wraps the original; returns the record untouched unless the gate opens). `vt_runner.py`,
`vt_core.window`, `vt_core.merge`, `VT_RULE`, `VT_CFG` and the base64 payload are byte-identical — the
merge is unchanged and decides as before.

**The gate: `VT2_MIN = 4000` rows.** Fires on 8/13 = 62 % of the measured tail windows. Why 4,000 and
not lower or higher (`VT2_MAX_ROWS` / `VT2_MAX_S` measured on all 12 misses: 7,376 rows and 41.8 s of
generation mean, plus ~20 s of extra fingerprint scoring):

| `VT2_MIN` | tail windows that fire | overlay total (400 mol, 4 workers) | of `BUDGET_S = 6000 s` |
|---|---|---|---|
| 1,000 | 23 % | ~0.60 h | 64 % margin |
| 2,000 | 46 % | ~1.00 h | 40 % margin |
| **4,000** | **62 %** | **~1.27 h** | **24 % margin — chosen** |
| ∞ (always) | 100 % | ~1.72 h | overruns, runner starts dropping molecules |

An always-on VT2 does not fit. 4,000 is the widest round gate that still fits, and the 38 % it leaves
out are precisely the molecules whose one-step tier already holds >4,000 window rows (~70 own-key
structures before the 50-cut) — the ones with least room for a second step. The gate is still a
**cost** choice: if the operator has slack, 2,000 is the better bet (see risk 2).

**Generation.** The pool is indexed by exact mass. For every exact transform-pair delta, ascending
`|delta|` so the cheap zero-delta isomerisations (`methyl_N`+`demethyl_N`, i.e. methyl migration
between two heteroatoms) are never starved by the deadline, the pool structures at
`mass ≈ target - delta` are the candidate parents; each is pushed through the pair with the same
`casmi.derive` table the tier was built from, up to 64 parents per delta group. A product is kept only
if its real RDKit mass lands inside the unchanged ppm window. Caps: `VT2_MAX_ROWS = 20,000`,
`VT2_MAX_S = 60 s`, `VT2_MAX_REACT = 100,000` reaction applications per molecule.

> Why not `casmi.derive.derive()`: it has a hard `budget = 800` reaction applications per parent, which
> it spends on the first combos it tries. On the trace molecule `gnps:CAITUXPUHRQZLS` the one true pool
> parent is 0.0004 Da off `target`, i.e. a zero-delta pair, and `derive()` returned 7 products and no
> truth. Self-enumerating the pair list is what makes the zero-delta case reachable.

**Scoring.** Same `f.z`, same window mean/sd, same K = 50 cut, same merge. A generated row carries
`prior = 0`, `pc = 0`, `nb = 0`: it has no measured route (no `n_par`, no `tfmask`, no `vt_lp`). In the
deployed config that is `W_TF = W_NP = 0` and `W_LP = 0.25`, so two-step rows are *mildly penalised*
against real tier rows by the learned-structure prior — the crowding mitigation, for free.

**Fail closed.** `score_one` is wrapped in a `try/except`; the original record is returned on any
exception, and an exception in the pool-index build only prints and leaves VT2 inert. Verified below.

**CPU only.** RDKit reaction SMARTS + numpy + pandas for the parquet read. No torch, no CUDA, no
device placement, no model loading. Verified by asserting the appended string contains no
`torch`/`cuda`/`device`/`half`, and by running it to completion with no GPU present.

## 3. Verification

`python -I -X utf8 analysis/deepseek/patch_vt2.py`:

```
  count(old) = 1 in cells [53] | count(old, unique cell) = 1
  count(old) = 1 in cells [53] | count(old, unique cell) = 1
[OK] old[114 chars, starts 'for name, b64 in _VT_FILES.items():\n    ']: cell 53, replaced 1x, ast.parse OK
[OK] old[77 chars, starts "nw = np.array([d['n_window'] for d in R."]: cell 53, replaced 1x, ast.parse OK
[OK] VT2_SRC compiles (7746 chars, 200 lines)
[OK] CPU only: no torch/cuda reference in VT2_SRC
patched cells: [53]; untouched cells byte-identical: True
wrote analysis/deepseek/work/patch_vt2_check.ipynb: OK
```

Each `old` occurs **exactly once**, in cell 53 only; every other code cell is byte-identical. The
output notebook is 986,442 B — **94.1 % of Kaggle's ~1 MB notebook limit** — so `vt2` must not be
stacked with more cell-adding variants without extending `make_variant.py`'s markdown-drop list.

**Local two-step run** (`analysis/deepseek/vt2_local_test.py`, the exact `VT2_SRC` string, 5 of the 12
class-3 misses in `out_class3/reach_twostep.csv`, CPU only, pool index built from
`pool_meta.parquet` in 0.2 s):

| molecule | target | rows | seconds | truth present |
|---|---|---|---|---|
| `gnps:CAITUXPUHRQZLS` | 262.1797 | 2,886 | 18.9 | **yes** |
| `gnps:LVDNCZLSNFMREW` | 262.1167 | 2,888 | 19.4 | **yes** |
| `enveda-np-examples:RMMXLENWKUUMAY` | 514.2372 | 12,689 | 60.0 (cap) | **yes** |
| `riken:MPDVSGSUYGUBLA` | 246.1527 | 28 | 13.8 | no |
| `enveda-np-examples:AQCHWTWZEMGIFD` | 365.0610 | 16,853 | 36.8 | **yes** |

Mean 7,069 rows, mean 29.8 s. Through the **shipped** config, on all 12 misses
(`analysis/deepseek/vt2_all12.py` → `work/vt2_all12.csv`): **10/12 truths recovered**, 13.3–60.0 s
(mean 41.8 s), 28–17,980 rows (mean 7,376). Misses only `riken:MPDVSGSUYGUBLA` (28 rows even at 1 M
reactions / 180 s — its delta groups yield almost nothing) and
`enveda-np-examples:OZWKMVRBQXNZKK`. Same 10/12 as the raised-budget sweep, so the caps are not what
costs the other two.

That 10/12, not 12/12, is the honest number, and it is lower than `big_class3.md`'s "12/12" for a
reason worth recording: the offline audit ran in the **inverse** direction (start at the truth, walk
back), where the starting set is one structure. Runtime generation walks **forward** from thousands of
pool parents, so the audit proves reachability, not that a 20,000-row forward generator finds it.

**Contract smoke test** (`analysis/deepseek/vt2_wrap_test.py`, synthetic one-step record): gate closed
returns the *same object*; gate open returns 50-length parallel lists, unique keys, finite scores,
descending `s`; forced failure returns the untouched one-step record. All pass.

## 4. Cost

The real test set is **1,213 rows / 400 molecules** (`data/test.parquet`) — not ~2,500.

- Gate fires on ~62 % → **~248 molecules**.
- Measured generation: mean 41.8 s (range 13.3–60.0 s). Extra fingerprint scoring at the base
  channel's ~2.7 ms/row for 7,376 rows ≈ 20 s (worst 20,000 rows ≈ 54 s).
- ≈ 62 s per triggered molecule → 248 × 62 = **15,380 s CPU**. At `os.cpu_count() = 4` workers:
  **≈ 3,845 s ≈ 1.07 h wall**.
- Base VT is ~0.2 h on 400 molecules (7.4 s/molecule ÷ 4). Total overlay ≈ **1.27 h against
  `BUDGET_S` = 1.67 h** — 24 % margin.
- Whole run: the a511 log's ~5 h + 1.07 h ≈ **6.1 h, inside the 9 h envelope.**

Worst case, every one of the 248 molecules hitting both caps: 248 × 114 s / 4 = 7,070 s = 1.96 h, over
`BUDGET_S`. That degrades safely rather than failing: `vt_runner` prints `BUDGET … reached after k/n
molecules`, calls `P.terminate()`, and the caller keeps the pipeline's own list for the molecules that
did not finish. If that risk is not acceptable, `VT2_MIN = 2000` cuts the worst case to 1.45 h and the
overlay to ~1.00 h.

## 5. What to add

In `kaggle/p500/make_variant.py`, next to the existing `patch1130` loader (line ~142):

```python
_sp2 = _ilu.spec_from_file_location('patch_vt2', Path(__file__).parent.parent.parent / 'analysis/deepseek/patch_vt2.py')
_pv = _ilu.module_from_spec(_sp2); _sp2.loader.exec_module(_pv)
V['vt2'] = list(_pv.P_VT2)
```

then build and submit from the a511-nist base:

```bash
python kaggle/p500/make_variant.py vt2 a511-nist
```

(`make_variant`'s `here` is `kaggle/<base>`, and only `a511-nist` carries the VT cell —
`kaggle/p500/casmi26-p500.ipynb` has none.)

## 6. Risks, in order

1. **The gate is a cost knob, not a recall predictor.** Window size did not track miss-ness in the
   evidence available, so `VT2_MIN` filters at random with respect to the failures it is meant to fix.
   With budget slack, lower it: 2,000 → +0.004 midpoint at ~1.00 h overlay; always-on → +0.0053 at
   ~1.72 h, which overruns the cap.
2. **Ceiling sits near the bottom of the promised range once the gate is applied.** One-step miss rate
   is 8.6 % bench-wide (`npar_vt_new == 0` on 127/1,475) but only 3.8 % on the class-3 proxy (12/313).
   At 8.6 % × 400 × 83 % recovery × ~0.12 reciprocal-rank credit ≈ +0.0085 ungated; at 3.8 % ≈ +0.0016.
   The 62 % gate scales both by 0.62 → **+0.0010 … +0.0053, midpoint ≈ +0.003**, i.e. at the low end of
   `big_class3.md`'s +0.004–0.008 and partly inside LB noise. This is the honest cost of the gate.
   `VT2_MIN = 2000` restores the midpoint to ≈ +0.004 for 40 % of the budget margin instead of 24 %.
3. **10/12, not 12/12.** `riken:MPDVSGSUYGUBLA` is unreachable by forward enumeration under any cap
   tested (28 rows produced even at 1 M reactions / 180 s).
4. **Notebook size.** 94.1 % of the 1 MB limit. Do not stack `vt2` with another cell-inserting variant.
5. **New run-time failure surface.** Three independent blocks are fail-closed (pool index, per-molecule
   generation, per-molecule scoring), and `vt_runner` already terminates on budget/stall keeping
   finished molecules, so the worst outcome is a no-op overlay for the affected molecules.

## Files

- `analysis/deepseek/patch_vt2.py` — `P_VT2`, the appended `VT2_SRC`, and the verifier.
- `analysis/deepseek/vt2_local_test.py` → `work/vt2_local.csv` — the 5-molecule run above.
- `analysis/deepseek/vt2_wrap_test.py` — gate-closed / gate-open / fail-closed contract test.
- `analysis/deepseek/vt2_all12.py` → `work/vt2_all12.csv` — all 12 misses through the shipped config
  (10/12 recovered, 41.8 s mean).
- `analysis/deepseek/vt2_proto.py`, `vt2_deep.py` → `work/vt2_deep.log` — the sweep and raised-budget
  cost floor that established the parent-cap dependency.
- `analysis/deepseek/vt2_trace.py` — why `derive()` misses the zero-delta parent.
- `analysis/deepseek/work/patch_vt2_check.ipynb` — the patched notebook (verification artefact only).
