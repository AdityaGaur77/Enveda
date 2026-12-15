# PARENT512 — parent-spectrum evidence on the 0.514 line

## Verdict

**NO-GO.** The patch is built, compiles and fits the kernel limit, but on the board the channel is a
**tie: 0.514 vs 0.514** (12-03). It is not worth a submission slot: the +0.002 that parent spectra
bought when it was first run (`0.510 → 0.512`, arms.md:17) has already been collected by the
ICEBERG+GLACIER line that produced the current 0.514, so stacking the two on top of each other
recovers nothing.

The offline discrimination is genuinely excellent (AUC **0.998** "is this the query's parent") and the
channel is cheap and rule-based, so this is not a failed idea — it is an **already-spent** one. The
evidence answers *"is this candidate from the right parent series"*, which the 0.514 pipeline already
answers; it does not answer *"which member of the series"*, which is what the 25 slots need.

---

## 1. What the patch does

`analysis/deepseek/parent512_patch.py` copies the `PS` feature out of `ishankarnick`'s parent-spectrum
notebook (`ref_notebooks/p514/casmi26-exp365-parent512-icegl065-r1lock/`) into the frozen kz VT cell.
The tier is `(parent structure, one transform)`, so for a query spectrum the *parent's* library
spectrum is an independent view of the same molecule once the precursor shift is allowed:

| piece | rule |
|---|---|
| `ps_consensus` | per structure and adduct: median precursor, peaks above `prec − 1.5`, `sqrt` of normalised intensity, 0.01 Da bins, drop < 3 bins, keep 60, L2-normalise |
| `ps_modcos` | greedy modified cosine, ±0.02 Da, trying both 0 and the precursor shift; returns `(score, matched peaks)` |
| `ps_evidence` | per tier row, best score over shared adducts against that row's parent library spectrum, `0` unless `matched ≥ minm = 4` |
| add | `prior += w · ps`, `w = 1.0`, over the **whole window before the K cut** |
| `gate: False` | order only — `s -= w · ps` after the fact, so the pipeline's own `f.z + prior` comparison stays intact |

Applied at notebook build (all edits `old ×1, new ×0`, one cell changed).

## 2. Build facts (verified)

| item | value |
|---|---|
| kz notebook | 998,664 bytes |
| patched notebook | **1,007,816 bytes** (+9,152), limit 1,048,576, headroom **40,760** |
| cells | 30 → 30, changed indices `[27]` |
| code cells that fail to parse | **0** |
| `_VT_FILES` literal | 38,146 → 46,588 chars |
| `VT_CFG` | 300 → 344 chars, adds `'PS': {'w': 1.0, 'minm': 4, 'gate': False}` |
| PS loader | 195 → 574 chars (`vt_pid.npy` + `train.parquet` resolved at runtime) |
| `vt_core.py` | 17,950 → 21,445 chars |
| `vt_runner.py` | 14,886 → 19,569 chars |

Output: `analysis/deepseek/work/parent512/casmi26-p514-kz-parent512.ipynb`.
`kaggle/p514-kz` was read only; nothing pushed.

## 3. Offline evidence — the signal is real and very strong

**Coverage** (`work/parent512/parent512_coverage.txt`): 1,790,273 competition-train spectra in
`[M+H]+`/`[M-H]-` collapse to **341,334** consensus spectra; **259,836 / 274,186** pool structures with
`train_sid >= 0` (94.8 %) get a usable parent spectrum; consensus peaks median 60, and 340,488 /
341,334 have ≥ 4 peaks.

**Discrimination** (`work/parent512/parent512_discrim.txt`): 1,499 sampled keys, 1,484 with a consensus.

| pair | median | mean | ≥ 0.5 | ≥ 0.8 |
|---|---|---|---|---|
| query → its true parent | **0.925** | 0.895 | 99.06 % | 85.92 % |
| query → a random parent | 0.050 | 0.083 | 0.40 % | — |
| matched peaks (true) | 45 | — | ≥ 4: 99.26 % | |

AUC (true > random) = **0.998**. After the `minm = 4` gate the true score is unchanged (median 0.925).

**Derivative → parent** (`work/parent512/parent512_deriv.txt`): 250 parents, 14,837 one-step pairs in
train, 88 scoreable with both spectra: median **0.580**, mean 0.545, ≥ 0.5 in **58.0 %**, ≥ 0.8 in
21.6 %, random 0.033, matched peaks median 24, AUC **0.951**.

## 4. Why an AUC of 0.998 buys nothing on the board

The measured quantity is *"does this candidate's parent have a library spectrum that matches the
query?"* — a **presence** test. In the 25-slot output every candidate is already inside the parent's
mass window and, in the 58 % of cases that clear `≥ 0.5`, dozens of them point at the *same* parent
spectrum. The evidence is therefore near-constant **across the 25 slots**, and a term that is
constant across the slots cannot reorder them. That is exactly what the board shows: 0.514 → 0.514.

The 0.512 arm worked because it was the *first* channel to assert "this molecule is in this series";
ICEBERG+GLACIER (`0.5/0.5` → 0.514) asserts the same thing on a structural axis. Both are one-direction
signals, so the second one adds ~0. Consistent with the whole 12-03 tail:

| arm | board |
|---|---|
| ICE/GL `0.5/0.5` (current) | **0.514** |
| ICE/GL `0.65/0.5` | 0.510 |
| ICE/GL `0.5/0.85` | 0.509 |
| ICE/GL `0.5/1.0` | 0.509 |
| `vt2` | 0.504 |
| `NLC` | 0.514 (tie) |
| **`parent512`** | **0.514 (tie)** |
| prior `1/(i+2)` | 0.513 |

Note the reference notebook itself was `parent512-icegl065-r1lock` — its parent512 was stacked on the
*worse* ICE setting (0.65 → 0.510 alone). Rebuilding it on the better 0.5/0.5 base does not rescue it;
it lands on the same 0.514.

## 5. What would have to be true for this to pay

The channel needs a **within-series** discriminator: of the 25 candidates that all belong to the same
parent, which one is the observed derivative. The parent spectrum is by construction identical for all
of them, so no transform-free spectral rule can supply it — that ordering is what the transform tier
already encodes, and the tier is what fails (truth tier rank median ~622 in the deep window). See
`absent.md` and `formula.md`: the bind is isomer depth inside the formula, not series membership.

## 6. Disposition

- Keep `work/parent512/casmi26-p514-kz-parent512.ipynb` as a **verified, deployable tie** — it is the
  cheapest known way to add parent-spectrum coverage if a future base loses ICE/GL.
- **Do not submit it.** A tie costs a submission slot and 40,760 bytes of headroom for 0.000.
