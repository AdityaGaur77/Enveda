# CPU risk assessment — the 0.514 fusion step in `kaggle/p514-vt2-cpu`

**Verdict: LIKELY FAIL.**

The submitted CPU notebook is the GPU notebook with **one inserted cell** and nothing else, and that cell only fakes
`nvidia-smi`. The frozen neural scorer it calls still demands CUDA (`assert torch.cuda.is_available()`, reached through
the literal string `'cuda'`), so on a GPU-less kernel the pipeline-and-neural cell aborts about a third of the way in —
before the VT-2 overlay and ~19 cells before the ICE/GL fusion cell. No `submission.csv`, no 0.514.

If that single gate were bypassed, the fallback verdict is **LIKELY LOWER**: ICEBERG on 4 cores measures ~1.8
predictions/s, so the fusion cell's 1,500 s ICE budget covers roughly 5 % of 400 molecules — a partial fusion, much
closer to 0.511 than to 0.514. The `_fw_budget` guard is *not* what removes 0.514 either; its only skip threshold is
8.60 h, and on 4 cores it more often just truncates the budgets (§4).

All numbers below are wall times / throughputs from local artefacts. **Leak status: timings only, no labels.** The paired
CPU/GPU kernels used the 12 visible molecules; the ICE-on-CPU throughput used the public `enveda-np-examples` panel. None
of it touches NIST data.

---

## 1. The two notebooks are the same notebook

| | GPU `kaggle/p514-vt2` | CPU `kaggle/p514-vt2-cpu` |
|---|---|---|
| cells | 30 | 31 |
| cell 0 | title markdown | **new** `nvidia-smi` stand-in (423 B) |
| cells 1–30 | — | **byte-identical to GPU cells 0–29** (30/30) |
| embedded frozen source | cell 7, `FROZEN_B64`, 373,731 B, sha256 `d1e757c2…` | cell 8, **same 373,731 B, same sha256** |
| `kernel-metadata.json` | `enable_gpu: true` | **`enable_gpu: false`** (the notebook JSON's stale `nvidiaTeslaT4` is ignored) |

Evidence: `analysis/deepseek/nb_equal.py` → `work/nb_equal.txt` (`gpu=30 cpu=31`, `identical: 30/30`);
`analysis/deepseek/cell_heads.py` → `work/cell_heads.txt`; `analysis/deepseek/frozen_blob.py` → `work/frozen_blob.txt`.
The whole CPU adaptation is these nine lines (`work/p514vt2/c00.py`):

```python
if shutil.which('nvidia-smi') is None:
    # write /kaggle/working/cpubin/nvidia-smi  ->  '#!/bin/sh' / 'echo CPU-only'
    os.environ['PATH'] = '/kaggle/working/cpubin:' + os.environ['PATH']
```

That makes `gpu_name()` (`c05.py:79-85`) print `CPU-only` instead of `none`. It does not touch `torch.cuda`, and nothing
else in the notebook was adapted for CPU. **The stand-in is cosmetic; every compute path is still the GPU path.**

---

## 2. What actually kills the run: the frozen neural scorer needs CUDA

CPU cell 11 (GPU cell 10) runs the public pipeline and then the neural stages. The scoring calls pass a literal `'cuda'`:

```python
# work/p514vt2/c09.py:121-123  — score_final_lists; the same 'cuda' literal recurs at L146 for the outsiders scorer
run_stage([sys.executable, CODE / 'neural_scores.py', BUNDLE, 'final_model.pt',
           ROOT / 'frozen_candidate_evidence.parquet', ROOT / 'effective_query_spectra.parquet',
           ROOT / 'neural_candidate_features.parquet', 'cuda'], ...)
```

and the embedded `neural_scores.py` (CPU cell 8, the pinned-sources cell; GPU cell 7) refuses a CPU host:

```python
def score(bundle,checkpoint,evidence,queries,output,device='cuda'):
    torch.set_num_threads(4)
    if device=='cuda': assert torch.cuda.is_available(),'GPU required for neural scoring'   # line 21
```

`torch.cuda.is_available()` is `False` on a CPU-only Kaggle kernel, so:

1. the scorer subprocess exits non-zero (`AssertionError: GPU required for neural scoring`);
2. `run_stage` re-raises — `c09.py:57-59` `raise RuntimeError(f'{name} failed with exit code {status}…')`;
3. `score_final_lists` catches it and returns `False` — `c09.py:125-127`;
4. CPU cell 11 then **raises before it can continue**: `c11.py:61`
   `shutil.copyfile(ROOT/'neural_candidate_features.parquet', ROOT/'neural_public.parquet')` →
   **`FileNotFoundError`** (the scorer died before writing the file), and if that line were guarded,
   `c11.py:79-80` `raise RuntimeError('The 0.468 V2 neural checkpoint is required; refusing silent 0.465 fallback')`.

This is a hard stop, not a silent fallback and not a lower score: the VT-2 cell (CPU cell 28) and the fusion cell
(CPU cell 30) never run, and the kernel exits with an error instead of writing a submission. Note that the code *says*
otherwise — `c09.py:126` prints "The 0.465 answers will be submitted." — but nothing implements that: `c11.py:61` is
plain code in the `else:` branch with no `try` around it, so the promised fallback is a log line and the next statement
is a traceback. The failure is deterministic
— the `'cuda'` literal is the *only* thing the CPU notebook's authors missed, and it is the first CUDA consumer in the
notebook's own code (`work/cpu_nb_cuda.txt` shows all 13 `cuda` occurrences in the CPU notebook: cells 8, 9, 24, 28, 30,
i.e. the same set as the GPU notebook).

---

## 3. Total wall time on 4 cores

Nobody has run the 400-molecule path locally. Every kernel log in `work/` and `kaggle/` is a **12-molecule commit run**:
`work/klogs/p482-smoke/execution_receipt.json` and `kaggle/nn480-ctrl/out/execution_receipt.json` both say
`processed_molecules: 12, is_full_run: false`, and every `V43_EXECUTION_RECEIPT` under `work/out_*` reads
`output_rows 400, processed_molecules 12, placeholder_rows 388`. So the total is assembled from paired CPU/GPU runs of
the same commit plus the 400-row engine passes.

**Leak status of every number in this section: timing only, no labels.** The paired kernels processed the 12 visible
commit molecules; the 400-row passes (`[e180lib]`, `[formula]`, `[uniq]`, `[vcat]`) ran on the public test list with
the submission unchanged. No NIST row, no ground truth.

### 3a. Measured, same commit (12 molecules), whole notebook

| kernel | device | last stream timestamp |
|---|---|---|
| `kout/vcat3/…vcat3.log` | cuda | 492.2 s |
| `kout/vcat/…vcat.log` | cuda | 507.7 s |
| `kout/e180lib/…e180lib.log` | cuda | 527.3 s |
| `kout/vcat-cpu/…vcat-cpu.log` | **cpu** | 600.2 s |
| `kout/vcat3-cpu/…vcat3-cpu.log` | **cpu** | 675.5 s |

CPU/GPU **1.18–1.37×**. Independently, `HANDOFF.md:2012`: "Whole pipeline on CPU = 11 min wall (vs 574 s on T4)" → 1.15×.

### 3b. Measured, same commit, per stage (`[p5tail].wall_s` and `timings`)

Raw seconds per run, and the ratio range over **all** GPU×CPU pairings (the numbers are small, so the "matched run"
ratio is noisy; the tail total is the reliable one):

| item (`[p5tail]` field) | cuda | cpu | ratio (all pairings) |
|---|---|---|---|
| `wall_s`, tail engine, 12 molecules | 239.1 / 248.0 / 255.1 / 260.6 / 271.6 / 286.4 | 313.1 / 315.5 / 324.5 / 350.1 | 1.09–1.46× |
| `timings["36"]` (bulk of the tail) | 127.0 / 132.6 / 133.1 | 154.4 / 157.0 / 158.2 / 172.6 | 1.16–1.36× |
| `timings["39"]` | 53.6 / 56.1 / 57.5 | 79.7 / 80.2 / 86.2 / 87.1 | 1.39–1.61× |
| `timings["37"]` | 20.8 / 21.3 / 24.6 | 25.2 / 26.0 / 34.6 / 44.2 | 1.02–2.13× |
| VT overlay, 12 molecules | 77–85 (already CPU) | 89–97 | 1.13–1.15× |

(`timings` keys are the frozen pipeline's own cell ids inside `p5tail_runner`, not cells of the p514 notebook.)

### 3c. Measured, 400-molecule passes (the only 400-row numbers that exist)

| pass | cuda | cpu |
|---|---|---|
| `[e180lib]` scan of 1.15 M reference rows | 49.0 s scan / 52.0 s total | 63.2 s / 67.2 s (**1.29×**) |
| `[formula]` 400 molecules | — | 72.0 s total (scoring 32.4, structures 31.2) |
| `[uniq]` 400 queries | 26.0–29.1 s | 31.2–70.5 s |
| `[vcat]` 400 molecules | 2.0–2.3 s | 0.8–1.9 s |

The two heavy per-400 passes cost ~1 minute each on CPU. So per-molecule marginal cost is small; the frozen pipeline's
20-minute floor is mostly fixed library work (Engine 2 rankers over the 774,943-structure pool, PubChem channel over
105.9 M keys, FPNet banks).

### 3d. Estimate for the real 400-molecule scoring rerun on 4 cores

- The hidden rerun of the committed notebook is **~3–5 h on a T4** (`HANDOFF.md:998`).
- That GPU figure already contains ~1,930 s of ICE/GL (≈1,281 s ICE + ≈650 s GLACIER, §5). Strip those, scale the rest
  by the measured 1.15–1.37×, and add back the full CPU allowance (9,400 s = 2.61 h):
  (3 h − 0.54 h)×1.15 + 2.61 h ≈ **5.4 h**;  (5 h − 0.54 h)×1.37 + 2.61 h ≈ **8.7 h**;  mid ≈ **7 h**.
- Two ICE/GL stages inside the notebook are *budget*-capped, not work-capped, so on CPU they expand to their full
  allowance instead of finishing early (that is the +2.61 h above):
  - the frozen pipeline's own ICE/GL cell (frozen cell 41) runs `run_ice(..., device='cuda', budget_s=ICE_BUDGET)` with
    `ICE_BUDGET = 5400` on a rerun (frozen cell 26; frozen cell 30 only lowers it to 300 when `IS_RERUN` is false) and
    `run_gl(..., budget_s=4000)`;
  - the p514 fusion cell gets `_fw_budget(1500)` for ICE and again for GL.
  Both are *thrown away* by the frozen pipeline (`BASE_ICE = False`, `CELL19_ICE = False`), but the CPU time is spent
  either way, so it is a hole in the budget, not just a loss of accuracy.

**Best estimate: the fusion cell starts at ~5.5–8.5 h of `NB_T0` (arithmetic 5.4–8.7 h; mid ≈ 7 h) and, when it runs at
all, ends 0.8 h later.** It cannot run past ~8.7 h — the fusion cell and the VT cell both clip themselves against the
same 8.75 h − 300 s clock — so the 9 h limit is not the risk. The risk is that at the pessimistic end the cell starts
after 8.60 h and its own guard skips ICE and GL entirely (§4), leaving the 0.511 bedrock.

---

## 4. Would `_fw_budget` skip ICE or GL?

The guard (`work/p514vt2/c30.py:30-40`):

```python
def _fw_left():   return 8.75*3600 - (time.time() - NB_T0) - 300.0
def _fw_budget(nominal):
    left = _fw_left()
    grace = 300.0 if left > nominal + 600.0 else 60.0
    return min(float(nominal), left - grace - 60.0), grace
```

with `_b, _g = _fw_budget(1500.0)`; ICE runs iff `_b >= 120` (L239), GL recomputes after ICE (L242) and runs iff its
`_b >= 120` (L243), else records `'skipped: session guard'` (L247/L249).

With `left = 31,200 − elapsed`:

| elapsed at the fusion cell | `left` | grace | ICE budget | GL |
|---|---|---|---|---|
| ≤ 8.083 h | > 2,100 s | 300 | **1,500 s** | recomputed after ICE |
| 8.083–8.217 h | 2,100→1,620 s | 60 | **1,500 s** (clamped by `min`) | recomputed after ICE |
| 8.4 h | 960 s | 60 | 840 s | second call: `left` = 120 s ⇒ `_b` = 0 ⇒ **skipped** |
| 8.5 h | 600 s | 60 | 480 s | skipped |
| 8.55 h | 420 s | 60 | 300 s | skipped |
| **8.60 h** | 240 s | 60 | 120 s (exactly the threshold) | skipped |
| > 8.60 h | < 240 s | 60 | **skipped** | **skipped** |

So: **the guard does not skip ICE or GL at the expected ~7 h.** Both would run with their nominal 1,500 s budgets. It
starts truncating ICE at 8.22 h, drops GL from ~8.4 h, and skips both at ≥ 8.60 h — all of which sit inside the
pessimistic half of the §3d range. Either way the result is not 0.514; the difference is between "truncated fusion",
"no fusion", and an outright failure.

---

## 5. ICEBERG / GLACIER speed on CPU, and what 1,500 s buys

| model | device | molecules | candidates | predictions | time | throughput |
|---|---|---|---|---|---|---|
| ICEBERG | **cpu** | 191 | 5,843 | 13,587 | 7,534.6 s | **1.8 pred/s** |
| GLACIER | **cpu** | 11 | 754 | 1,524 | 125.6 s | **12.14 pred/s** (threads 2) |
| ICEBERG | cuda | 12 | 814 | 1,599 | 38.5 s | 41.56 pred/s |
| GLACIER | cuda | 11 | 793 | 1,599 | 18.6 s | 85.88 pred/s |
| GLACIER | cuda | 99 | 7,924 | 19,743 | 206.7 s | 95.54 pred/s |

Sources: `work/isobench/ice/ice_out_env.json.meta.json` (`"device": "cpu"`, `torch 2.14.1+cpu`, chunks of ~3,000 jobs
taking ~1,500–2,000 s — the 1.8 pred/s figure is the whole 191-molecule run); `work/out_base_v29/gl_work/gl_out.json.meta.json`
(`"device": "cpu"`, `"torch": "2.10.0+cpu"`, "model loaded on cpu (…, threads 2)"); GPU numbers from
`kaggle/nn480-ctrl/out/submission_pipeline.log` and its siblings.

Consequences for the 0.514 step, which needs ICE/GL over **all** same-formula groups in 400 top-25 lists:

- The 12-molecule GPU run scored 1,599 ICE jobs ⇒ a 400-molecule rerun is ≈ **53,300 jobs**.
- ICE on a T4: 53,300 / 41.56 ≈ **1,281 s** — which is exactly why `_fw_budget`'s nominal is 1,500 s.
- ICE on CPU: 53,300 / 1.8 ≈ **29,600 s ≈ 8.2 h**. A 1,500 s budget covers ≈2,700 jobs ≈ **20 of 400 molecules (~5 %)**.
  The frozen pipeline's 5,400 s ICE allowance covers ≈18 %.
- GLACIER: GPU ≈650 s (fits); CPU ≈4,600 s ⇒ 1,500 s covers ≈ **33 %**.

The fusion cell applies `rerank_multi` only to groups with ≥2 covered candidates, so partial coverage mostly means
"most molecules unchanged". With the exp355 step worth +0.003 overall, a 5–35 % coverage should land around **0.511–0.512**,
not 0.514.

**Stratum note (reported separately, as always):** the fusion gain is concentrated in the timsTOF stratum. The budget
stops the ICE runner part-way through its item list, so CPU coverage is a list prefix, not a stratified sample — the
timsTOF molecules get no priority, and the per-stratum gain that the GPU run realised is lost in the same proportion as
everywhere else.

One further caveat: the CPU numbers above come from a 2-thread GLACIER run and a 191-molecule ICE run on this
workstation, not on a Kaggle 4-vCPU image. The 191-molecule bench is the public `enveda-np-examples` panel
(`work/isobench/ice/ice_in_env.json`: 191 molecules, 5,843 candidates, 71 predictions per molecule, i.e. a lower
candidate density than the pipeline's 133), and per-prediction throughput is what transfers; treat ~2 pred/s as the
right order of magnitude (20–25× slower than the T4), not as a precise budget for Kaggle.

**Timing only, no labels:** the bench inputs carry the public candidate lists, not answers; the fusion coverage
statement is a throughput deduction, not a measured score.

---

## 6. CUDA requirement, per touchpoint

| touchpoint | code | behaviour on a GPU-less kernel |
|---|---|---|
| neural scorer | `neural_scores.py:21`, called with literal `'cuda'` at `c09.py:122,146` | **CRASH** (`AssertionError: GPU required for neural scoring`) |
| frozen pipeline ICE cell | frozen cell 41 `run_ice(..., device='cuda', budget_s=5400)` | silent fallback (`cuda unavailable -> cpu` in the runner log), budget-capped |
| frozen pipeline GL cell | frozen cell 41 `run_gl(..., device='cuda', budget_s=4000)` | silent fallback, budget-capped |
| FPNet model banks (pipeline, VT, vcat) | `dev = 'cuda' if torch.cuda.is_available() else 'cpu'` | correct: `'cpu'` |
| VT overlay | `dev = CFG.pop('DEVICE','cpu')` + `if dev=='cuda' and not torch.cuda.is_available(): dev='cpu'` | already CPU on the GPU kernel too |
| fusion cell | `_dev = 'cuda' if torch.cuda.is_available() else 'cpu'` (`c30.py:236`) | correct: `'cpu'` |
| `torch.cuda.empty_cache()` (runners, pipeline, VT) | sometimes guarded (`if dev=='cuda'`), sometimes not | no-op on a CPU-only build, does not raise |

The runners are CPU-capable: `ice_runner.py:669-671`
`if dev.startswith('cuda') and not torch.cuda.is_available(): log('cuda unavailable -> cpu'); dev='cpu'` (same in
`gl_runner.py`), and both were taken to completion on CPU locally (191-molecule ICE, 11-molecule GL). There is no
CUDA-only kernel in either forward model. The *only* hard CUDA requirement in the whole notebook is the neural scorer.

---

## 7. What this means for the submission

1. **As submitted, the CPU kernel cannot produce 0.514 or 0.511 — it produces an error.** It will spend ~1–2 h on the
   frozen pipeline plus up to 2.6 h of budget-capped ICE/GL inside it (whose scores are then discarded, since
   `BASE_ICE=False` and `CELL19_ICE=False` in the frozen source), then die in the neural step of the same cell.
2. **The cheapest real fix** is to pass `'cpu'` (or a computed device) to `neural_scores.py` at `c09.py:122,146` and let
   `torch.set_num_threads(4)` do its work; that keeps the pipeline's arithmetic exact and only changes device.
3. **Even with that fix, 0.514 is out of reach on 4 cores**: ICE at ~2 pred/s covers ~5 % of the 400 molecules inside
   the 1,500 s fusion budget. A CPU rerun would be worth roughly 0.511–0.512.
4. The 9 h wall clock is a secondary constraint (§4: the guard starts truncating ICE at 8.22 h and skips everything past
   8.60 h); the primary constraint is ICE throughput — ~2 pred/s against ~53,300 needed predictions.

---

## 8. Ten-line summary

1. `p514-vt2-cpu` is `p514-vt2` byte-for-byte plus one inserted cell (30/30 identical); the cell only fakes `nvidia-smi`.
2. That stand-in makes `gpu_name()` print `CPU-only`; it does not affect `torch.cuda.is_available()`.
3. **Verdict: LIKELY FAIL** — the neural scorer is called with literal `'cuda'` and asserts CUDA (`neural_scores.py:21`).
4. On a CPU kernel that assert raises, the stage exits non-zero, and the calling cell dies on a missing parquet (plus an explicit `RuntimeError`).
5. That is CPU cell 11 of 31: the VT-2 cell (28) and the fusion cell (30) never run; no submission is written.
6. Measured CPU/GPU ratios (same 12-molecule commit): whole notebook 1.18–1.37×, tail wall 1.09–1.46×, 400-row scans 1.29×.
7. Estimated 400-molecule rerun: fusion cell starts at ~5.5–8.5 h of `NB_T0` (mid ~7 h; GPU ~3–5 h total), incl. up to 2.6 h of budget-capped ICE/GL.
8. `_fw_budget` only skips at ≥ 8.60 h, but it already truncates ICE from 8.22 h and drops GL from ~8.4 h — inside the range.
9. ICEBERG on CPU measures **1.8 pred/s** vs 41.56 on a T4 (23×); 400 molecules need ~53,300 jobs, so 1,500 s buys ~5 % coverage.
10. Net: crash as submitted; with the device literal fixed, ~0.511–0.512 (partial fusion), never 0.514. Timings only — no labels, no NIST.
