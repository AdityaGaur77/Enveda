# Structural diff: `kaggle/a511-nist` (LB 0.511) vs the 8 newest public notebooks (`ref_notebooks/new1130`)

Raw data: `analysis/deepseek/diff1130_raw.txt` (produced by `analysis/deepseek/diff1130.py`).
Ours: `kaggle/a511-nist/casmi26-a511-nist.ipynb` — 31 code cells, hidden bundle `sha1:4bae860b6001` (46 cells).
Cell indices below are **0-based indices in the notebook's full cells array** (code + markdown), the same index
the raw file uses, so every row can be checked against `diff1130_raw.txt`.

Replace strings in §4 were machine-checked against the notebook (`analysis/deepseek/_verify1130.py`): every
`old` occurs **exactly once** and every `new` is absent today.

---

## 1. What the comparison shows

- **All 8 notebooks run the identical hidden pipeline.** Each carries the same `FROZEN_B64` blob, sha1
  `4bae860b6001` / 46 cells — ours included. No notebook hides an extra stage; every difference is in a visible cell.
- **8 candidates collapse to 6 unique notebooks** (byte-identical copies, see §2). That is the whole population
  of new public work since the last diff.
- **No notebook contains a new rank-1 mechanism.** The three genuinely new *ideas* in the batch — FORMULA
  (formula posterior), CONGENER (one biosynthetic step from a neighbour), Stage 12 / Stage 13 (de-novo
  re-ranker and enumeration) — are all **rank-2-and-below by their own code and comments**, and two of them
  hard-lock ranks 1-2 in an `assert`-style guard. FORMULA's author even writes the measured delta: *"MRR delta
  exactly 0.00000"*.
- **The only rank-1-capable deltas in the whole batch are the ExtLib band knobs**, and only one notebook
  (`rishabhbafnaiiitd`) has them: `ENABLE_EXTLIB2=True` (adds Source C), `EXTLIB_TAU 0.80→0.78`,
  `EXTLIB_TIER2_TAU 0.72→0.70`. Our repo already assembled exactly this as `kaggle/p512` (built 2026-11-24,
  never pushed). It is the only item in this report I would spend a submission on.
- **Everything else is rank-1-blind by construction** (the merge/rerank functions read the leader from a
  protected slot) or a no-op / already shipped:
  - VT `kmax` 1→10: the rank-1 insert test uses `c1` in both cases; `kmax` only caps *later* inserts (§4, note).
  - VT `NEURAL_K` 40→50: re-orders virtual candidates, so it *can* change which one is offered at rank 1, but only
    inside the channel's own shortlist.
  - `POP_W/SPEC_W/NP_W`, `LIB_HIT_GATE`, `DUAL_MODE_MAX_PPM`, `EXTLIB_TIER2_TAU`, `NPX_LAM`, `TIMSTOF_SCALE`:
    ranks 2-25 only.
  - `E180X 1.1`: rank-1-capable, but **already ours** (`kaggle/p505*`, part of the 0.505 line) — not new.
- **Quantitative scale** (hidden test = 1,960 molecules; rank 1 carries 0.44 of the 0.511, the whole ranks 2-25
  tail carries ≈0.07): one rank-2→rank-1 move is worth 0.5/1960 = **0.00026**. A tail-only knob needs ≈4× as
  many moved answers as a rank-1 knob for the same gain, and the two public rank-2 hedges below (tier-2 extlib,
  docprior) have already been swept flat once (`HANDOFF`: *"NP weight, APRIOR weight and library count are flat"*).

---

## 2. Notebooks compared

| notebook (folder) | claimed score (first md) | code cells | same / changed / new vs ours | note |
|---|---|---|---|---|
| `hbnothave_casmi26-vt520-route` | 0.518, 0.520 (title *Apex v2450 Adduct Gated VNPs 518*) | 32 | 24 / 6 / 2 | sha256 `67d21b333458` |
| `jtheyogi_...apex-v2450-adduct-gated-vnps-518` | — | 32 | — | **byte-identical copy** of the row above |
| `jtheyogi_...apex-sovereign-congener-0522` | 0.520 | 35 | 23 / 6 / 6 | sha256 `cfbfc967f0e4` |
| `mraz1006_...0513-fork-sovereign-congener` | — | 35 | — | **byte-identical copy** of the row above |
| `listenj_casmi26-pub511-rr8both-v1` | 0.511 | 25 | 2 / 12 / 11 | 0.500-era layout; `V8='BOTH'` so RR8 is **live** |
| `mohitnehete2005_...apex-515-sota-vt-tier-v13` | 0.509 (list of 12 scores) | 24 | 2 / 12 / 10 | same 0.500-era layout; `V8='MASS'`, RR8 dead |
| `mraz1006_...0512-v12-npxlam038` | 0.511, 0.510 | 31 | 29 / 2 / 0 | one-knob fork of ours |
| `rishabhbafnaiiitd_...0-518-virtual-tier-consensus` | 0.518 | 32 | 23 / 6 / 3 | the only ExtLib-knob notebook |

Titles are not evidence: the same public line has claimed 0.509/0.511/0.518/0.520 across these copies, and the
0.510 sibling measured 0.503 on our account. Treat all claims as noise.

---

## 3. Every code difference, per notebook

Legend for "class": **NEW** = idea not in a511 · **KNOB** = value/config delta · **OLD** = an older copy of a stage
we already run in newer form · **NO-OP** = cannot change any output on the hidden rerun · **CLOSED** = in the
closed list (`TASK_DIFF1130`) · **SHIPPED** = already in another of our notebooks.

### 3.1 `hbnothave_casmi26-vt520-route` (= `jtheyogi_...vnps-518`)

| cell | difference | class |
|---|---|---|
| 1 | new "Picture" cell (diagram + a bar chart; `if KAGGLE_IS_COMPETITION_RERUN is None`) | NO-OP |
| 3 | config: `V28/V29` comments, **+`V30_PARITY_ROLLBACK`**, `COMMIT_MODE 'smoke'→'fast'`, VT knobs hoisted (`ENABLE_VT`, `VT_RULE` with `kmax=10`, `VT_CFG`, `VT_SMOKE_N`, `VT_SESSION_S=8.75*3600`) | KNOB (+1 closed rollback) |
| 15 | `BUNDLE` cell: adds `casmi-scorer-x1full` / `casmi26-scorer-v2-model` to the module-scan skip list; fast-commit path now writes 25 dummy SMILES instead of `sample_submission.csv` | NO-OP (commit mode only) |
| 27 | ExtLib Source A: **NIST row filter deleted** (4 lines) | see §5 (rule risk) |
| 33 | APRIOR: `globals()['_AXV_STATE'] = (models, cfeats, seen)` | NO-OP (feeds the AXV cell) |
| 41 | **new cell**: AXV adduct gate (`_AXV_MODE='gate'`, `_AXV_W=0.25`) | CLOSED |
| 42 | VT cell rewritten: `vt_run(...)` fail-closed with `pipeline_done`, `vt_audit.json`, **8.75 h session cap**, `_vt_find` skips `sample_submission` paths, `_VT_VERSION '1.0.0'`; `_VT_FILES` blob is a **new `vt_core.py`** (17,950→18,023 B) that dedupes the non-`fill` return path | mostly NO-OP; the dedupe is a no-op under our `fill=[3,8]`; session cap is the only real gain (§4 R12) |
| 44 | report cell: `vt_audit.json` added, snapshot fallback chain | NO-OP |

### 3.2 `jtheyogi_...sovereign-congener-0522` (= `mraz1006_...0513-fork`)

| cell | difference | class |
|---|---|---|
| 1 | config: `DUAL_MODE_MAX_PPM 3.0→4.5`, `NPX_LAM 0.35→0.38` | KNOB |
| 2 | session: prints a "quantum linalg acceleration cache" line if a matching dataset is mounted | NO-OP |
| 23 | `TIMSTOF_SCALE = 1.0 - (-1.5)e-6` → `1.0 + (-1.5)e-6` (sign flip of the timsTOF offset) | KNOB |
| 25 | ExtLib Source A: NIST row filter deleted | see §5 |
| 35 | NPX: fallback default `0.35→0.38`, trailing blank line | KNOB (cosmetic default) |
| 36 | NPF: one banner comment line removed | NO-OP |
| 38 | **new cell**: E180X **1.1** (`_EX_VERSION "1.1.0"`, `_EX_COMMON_MIN=2`, `_EX_SOLO_A=("pluskal_ms2","drug_plus")`, tier A now includes solo-library structures **at every rank, rank 1 too**) | SHIPPED (`kaggle/p505*`, 0.505 line) |
| 51 | **new cell**: VT as plain-source `VT_*_PY` literals (source byte-identical to ours), `VT_RULE c1 1.5→1.35, kmax 1→10, fill [3,8]→[2,10]`, `VT_CFG NEURAL_K 50`, 3rd scorer `[v80, 0.15]` | KNOB + CLOSED |
| 52 | **new cell**: FORMULA — GBM element counts → formula posterior, "moves that candidate to rank 2. **Rank 1 is never touched**… MRR delta exactly 0.00000" | NEW, rank-2 only |
| 54 | **new cell**: Stage 12 "Sovereign Re-Ranker" — `# STRICT LOCK: Ranks 1 and 2 are 100% sacred and never moved!` | NEW, rank-3+ |
| 56 | **new cell**: Stage 13 Class-3 enumeration — `# Strictly locks Ranks 1 & 2: (parts[:2] + ins + tail)[:25]` | NEW, rank-3+ |
| 58 | **new cell**: CONGENER — one `CG_TF` step from a spectrally linked neighbour, inserted "at rank 2-3 (weak T) or 3. Rank 1 and [rank 2 stay]" | NEW, rank-2/3 only |

### 3.3 `listenj_casmi26-pub511-rr8both-v1`

0.500-era layout (one cell per stage). 2 identical, 12 changed, 11 new — but 10 of the 11 extra cells are
**older copies of stages a511 already runs in a newer form**:

| cell | difference | class |
|---|---|---|
| 2 | session: design tokens (`FONT`, `QUIET_GRAY`, `PALETTE`, `ACCENT/SECOND`) | NO-OP |
| 1 | config: 0.500-era config block; **`V8='BOTH'` → `RR8 = V8 in ('RR','BOTH')` is True** | CLOSED (RR8) |
| 3 | new: house-style helper (`engine/33_style.py` copy) | NO-OP |
| 4 | new: `FIELD = {}` (figure removed for notebook size) | NO-OP |
| 5 | pinned sources: older `MODULES` set | OLD |
| 6 | stage machinery: older merged cell | OLD |
| 8 | `BUNDLE`/`materialise_sources`: older `runner.py` | OLD |
| 9, 11 | `import … traceback` split | NO-OP |
| 12 | new: v8 `MASS_PEN`/`MASS_PPM` table cell (we have it inside cell 20) | OLD |
| 13 | `LIB_MAX = {}` + mass-rank-1 rule: older split of our cell 20 | OLD |
| 14 | new: v8 mass rank-1 rule + **RR8 learned isomer reranker** (sha256-pinned features/overlay/model) | CLOSED |
| 15 | new: `_NNET_NOTEBOOK = True` | NO-OP |
| 16 | new: 0.500 APEX extlib overlay (TAU 0.80 / TIER2 0.72 / LIB_TAU 0.90) | OLD (superseded by our Stage 7) |
| 17 | new: per-layer report table cell | OLD |
| 18 | new: P5 tail as its own cell | OLD (we have) |
| 19 | new: FR 3-25 **after** P5 tail | OLD (we have: `RUN_FR325_AFTER_P5=True`) |
| 20 | APRIOR: older copy | OLD |
| 21 | new: `_UNIQ_NOTEBOOK = True` | NO-OP |
| 22 | NPX: older copy (`_NPX_ALT_MIN` 0.6, `TEST_SIGNATURE` md5 guard) | OLD |
| 24 | E180X **1.0** (older) | OLD |
| 25 | VT cell: 0.500-era VT, `VT_RULE` identical to ours (`kmax 1`) | OLD |

### 3.4 `mohitnehete2005_...apex-515-sota-vt-tier-v13`

Same 0.500-era cells as §3.3 (indices 9-47), with `V8='MASS'` so **RR8 is dead code**, and one functional delta:

| cell | difference | class |
|---|---|---|
| 49 | `VT_RULE … 'kmax': 1` → `'kmax': 10` (all else identical to ours) | KNOB |
| 9, 10, 11, 12, 15, 16, 18, 19, 21, 23, 24, 26, 28, 29, 31, 37, 39, 41, 43, 46, 47 | the 0.500-era copies listed in §3.3 | OLD / NO-OP |

### 3.5 `mraz1006_casmi26-0512-v12-npxlam038`

29 identical, 2 changed, 0 new — the smallest possible fork:

| cell | difference | class |
|---|---|---|
| 3 | `NPX_LAM = 0.35` → `0.38` | KNOB |
| 27 | ExtLib Source A: NIST row filter deleted | see §5 |

### 3.6 `rishabhbafnaiiitd_...0-518-virtual-tier-consensus`

| cell | difference | class |
|---|---|---|
| 1 | config: `POP_W, SPEC_W, NP_W 0.12,0.12,0.12 → 0.12,0.05,0.025`; `LIB_HIT_GATE 0.78→0.87`; `EXTLIB_TAU 0.80→0.78`; `EXTLIB_TIER2_TAU 0.72→0.70`; `ENABLE_EXTLIB2 False→True`; `DUAL_MODE_MAX_PPM 3.0→4.5`; `NPX_LAM 0.35→0.38` | KNOB |
| 2 | session: linalg-cache print | NO-OP |
| 23 | `TIMSTOF_SCALE` sign flip | KNOB |
| 25 | ExtLib Source A: NIST row filter deleted | see §5 |
| 35 | NPX fallback default `0.35→0.38` | KNOB (default only) |
| 36 | NPF: banner comment line removed | NO-OP |
| 38 | **new cell**: E180X 1.1 (same cell as §3.2) | SHIPPED |
| 51 | **new cell**: VT plain-source, `kmax 10`, `NEURAL_K 50`, 3rd scorer | KNOB + CLOSED |
| 52 | **new cell**: Figure 11 (RDKit grid of the first submission row + a *synthetic* mirror plot with hard-coded arrays) | NO-OP |

---

## 4. Ranked: the genuinely new changes, with exact replace strings

Nothing in this batch is a new mechanism. The table is every surviving delta, most promising first.
Apply with a **plain string replace on the `.ipynb` JSON** (each `old` occurs exactly once); all live in
**cell 3 (Configuration)**, **cell 25 (dual-mode)**, **cell 37 (NPX)** or **cell 53 (VT)**.

| # | change | replaces (`old` → `new`) | what it does | rank 1? | promise |
|---|---|---|---|---|---|
| **R1** | `ENABLE_EXTLIB2 = False → True` | `ENABLE_EXTLIB2 = False        # Ablation gate: isolate N-1c on v14 ExtLib (Source A+B) before enabling Source C` → same with `True` | turns on **Source C** (`nakhun/casmi26-extlib2`: GNPS2 + MassBank + MSnLib) inside the Stage-7 overlay; every extra reference can become a direct-hit promotion | **YES** — the promotion branch writes `match_smi` at slot 0 | the only lever here that touches the 0.44. Needs the `nakhun/casmi26-extlib2` files mounted (guard at `ours_cells.py:2608`: silently no-ops if absent). Already packaged as `kaggle/p512` |
| **R2** | `EXTLIB_TAU 0.80 → 0.78` | `EXTLIB_TAU = 0.80             # Verified 0.487 v14 …` → `EXTLIB_TAU = 0.78             # …` | lowers the direct-hit promotion cosine from 0.80 to 0.78 (and, via `gate_tau = min(TAU, TIER2_TAU)`, lets more molecules into the loop). Our own Figure 10 cell sweeps exactly `[0.72, 0.75, 0.78, 0.80, 0.84, 0.88]` | **YES** — same branch, lower bar | paired with R1; the public 0.512 line uses 0.78 |
| **R3** | `VT_CFG … 'NEURAL_K': 50` | `VT_CFG = {'BUDGET_S': 6000, 'NEURAL': [['casmi26-scorer-v2-model/**/final_model.pt', 0.125], ['casmi-scorer-x1full/**/final_model.pt', 0.375]], 'W_TF': 0, 'W_NP': 0, 'W_LP': 0.25, 'LP': 'vt_lp_e1.npy'}` → insert `'NEURAL_K': 50,` before `'W_TF'` | re-orders the first **50** (instead of the runner default 40) virtual candidates by the 2-scorer ensemble before the merge walk | YES, indirectly — it sets which virtual candidate is offered first, i.e. the one tested for the rank-1 slot | small: only members 41-50 can change, and only if a scorer disagrees |
| **R4** | `VT_RULE kmax 1 → 10` | `VT_RULE = {'mode': 'score', 'c': 1.0, 'c1': 1.5, 'pmin': 1, 'kmax': 1, 'strat': 'notrestpos', 'fill': [3, 8], 'cmp1': True}` → `… 'kmax': 10, …` | allows up to 10 virtual inserts instead of 1 | **no** — the first insert (the only one that can take slot 0) uses `c1` in both cases; `kmax` only caps *later* inserts. `kmax=15` was already flat | tail-only; already-swept family (kmax 1/15) |
| **R5** | `POP_W, SPEC_W, NP_W = 0.12, 0.12, 0.12` → `0.12, 0.05, 0.025` | exactly that line (cell 3) | rebalances the calibrated DocPrior: spectrum weight 0.12→0.05, NP weight 0.12→0.025, population unchanged. Note ours' *code defaults* are already `0.10 / 0.05 / 0.02`, so this mostly undoes the config override | no — the weights are read only in `pxm_merge`'s `rest` sort; the leader is fixed before it | tail-only; "NP weight … flat" per HANDOFF; the only untested half is `SPEC_W` |
| **R6** | `EXTLIB_TIER2_TAU 0.72 → 0.70` | `EXTLIB_TIER2_TAU = 0.72       # Tier-2 Rank-2 hedge …` → `… = 0.70       # …` | widens the rank-2 hedge band `[TIER2_TAU, TAU)` from 0.08 to 0.08→0.10 (and lowers the entry gate) | no — tier-2 writes `[smis[0], match_smi] + …`, leader untouched by construction | tail-only; the public line claims +0.002 for the hedge we already have |
| **R7** | `LIB_HIT_GATE 0.78 → 0.87` | `LIB_HIT_GATE = 0.78` → `LIB_HIT_GATE = 0.87` | raises the library cosine a candidate needs before the spectrum weight `SPEC_W` applies in `pxm_merge` (and the `lib_hit_molecules` audit) | no | tail-only, and it interacts with R5 (both act on the same term) |
| **R8** | `DUAL_MODE_MAX_PPM 3.0 → 4.5` | `DUAL_MODE_MAX_PPM = 3.0             # Strict 3.0 ppm …` → `… = 4.5             # …` | loosens the `[M+H]+`/`[M-H]-` neutral-mass consensus tolerance for the Stage-6c sync | no — the cell is "ranks 2-25, rank-1 protected" | tail-only |
| **R9** | `NPX_LAM 0.35 → 0.38` | `NPX_LAM = 0.35` → `NPX_LAM = 0.38` (optionally also `_NPX_LAM = float(globals().get('NPX_LAM', 0.35))` → `0.38` in cell 37) | stronger NP-likeness term in the NPX tail sort | no — `npx_reorder`'s rank-1 swap is a threshold-only head move that never reads `lam` (it reads `_NPX_LEAD_MAX` / `_NPX_ALT_MIN` / `_NPX_ALT_DEPTH`) | tail-only; `0.27` was tested flat |
| **R10** | `TIMSTOF_SCALE` sign flip | `    TIMSTOF_SCALE = 1.0 - (-1.5) * 1e-6` → `    TIMSTOF_SCALE = 1.0 + (-1.5) * 1e-6` | flips the timsTOF offset applied to the dual-mode neutral mass from +1.5 ppm to −1.5 ppm | no | tail-only; the current sign is the one the 0.495→0.511 line was tuned with, and `adduct1_notes.md` measured the +1.5 ppm convention. Treat the flip as a claim, not a fix |
| **R11** | E180X 1.1 | *(no replace — it is a whole-cell swap; see `kaggle/p505-nist-refmis`, cell at `"source": "# ===== Ours: E180X 1.1 …"`)* | tier A grows to solo-library structures (`pluskal_ms2`, `drug_plus`) at **every rank, rank 1 included**; common-compound exemption (`_EX_COMMON_MIN=2`) | **YES** | **not proposed: already ours.** It is the `+ NPX + E180X 1.1 = 0.505` line we shipped on 2026-11-23. a511 carries 1.0.1 |

**Risk fix (not a score change), R12 — VT has no session guard.** Every other stage in a511 checks
`NB_T0` before it runs (N-1c, P5, FR, APRIOR, UNIQ, NPX, E180X), but the VT overlay runs *last* with
`BUDGET_S = 6000` and no wall-clock check — a slow pipeline plus a 100-minute overlay can cross Kaggle's 9 h
limit and lose the whole submission. `hbnothave` adds exactly this guard:

```text
old:     cfg = dict(VT_CFG); cfg.pop('LOUD', None)
new:     cfg = dict(VT_CFG); cfg.pop('LOUD', None)
         _t0 = globals().get('NB_T0')                # session guard: the hidden run must end before Kaggle's 9 h limit
         if _t0:
             _left = 8.75 * 3600 - (time.time() - float(_t0)) - 900
             print(f'[vt] session {(time.time() - float(_t0)) / 3600:.2f} h, overlay budget {min(float(cfg.get("BUDGET_S", 6000)), _left):.0f} s', flush=True)
             if _left <= 600:
                 raise RuntimeError('session nearly over: VT overlay skipped')
             cfg['BUDGET_S'] = min(float(cfg.get('BUDGET_S', 6000)), _left)
```

The `raise` is swallowed by the cell's own `try/except` (line 5987), which keeps the pipeline submission and
prints the traceback — i.e. it degrades to "no VT" instead of "no submission".

---

## 5. Dropped, and why

| item | where | why dropped |
|---|---|---|
| **ExtLib NIST filter deletion** (4 lines in cell 27) | hbnothave 27, jtheyogi 25, mraz 27, rishabh 25 | re-admits the ~117 NIST-derived reference rows the host rule 750330 forbids. Measured cost of *removing* them: **0.000** (`p500-nist` 0.500 vs `p500` 0.500), so re-adding them gains nothing and only adds rule risk. **Do not apply.** |
| **AXV adduct gate** (new cell + `_AXV_STATE` hand-off) | hbnothave 41, 33 | closed list (`AXV gate`). |
| **3rd VT scorer** `[v80, 0.15]` | listenj, mohit, jtheyogi, rishabh | closed list (`3rd VT scorer (s3)`). |
| **RR8 learned isomer reranker** | listenj (`V8='BOTH'` → **live**), mohit (dead) | closed list (`RR8 full reranker`). Note listenj is the first public copy we have seen with RR8 actually switched on; it is still the closed item and it is the only functional difference between listenj and mohit. |
| **VT `c1 1.5→1.35`, `fill [3,8]→[2,10]`** | jtheyogi 51 | closed family (c1 1.0/1.15/1.25, fill variants); 1.35 / [2,10] merely interpolate between already-measured points. |
| **FORMULA** (formula posterior, rank-2 hedge) | jtheyogi 52, rishabh shares it | rank-2 only by construction, and the author's own panel measurement is *MRR delta exactly 0.00000* (fires 11-22 times). |
| **Stage 12** (Sovereign Re-Ranker) | jtheyogi 54 | `# STRICT LOCK: Ranks 1 and 2 are 100% sacred` — cannot touch rank 1 or 2. |
| **Stage 13** (Class-3 enumeration) | jtheyogi 56 | `(parts[:2] + ins + tail)[:25]` — ranks 1-2 passed through. |
| **CONGENER** | jtheyogi 58 | inserts at rank 2-3 only ("Rank 1 and [2] never touched"). |
| **E180X 1.1** | jtheyogi 38, rishabh 38 | shipped by us on the 0.505 line (§4 R11). |
| **VT cell rewrite** (`vt_run`, `vt_audit.json`, `_vt_find` skips `sample_submission`) | hbnothave 42, jtheyogi/rishabh 51 | same algorithm, same `VT_*_PY` source; only the session cap (R12) and a path-resolution hardening are new. |
| **New `vt_core.py` blob** (dedupe the non-`fill` return) | hbnothave 42 | dead under our `fill=[3,8]` (that branch already dedupes). Not worth re-encoding a 17.9 kB base64 blob. |
| **Config hoist + `V30_PARITY_ROLLBACK`** | hbnothave 3 | same values as ours, just movable; the rollback switch is a debugging aid. |
| **`COMMIT_MODE 'smoke'→'fast'` + BUNDLE dummy-list fast commit** | hbnothave 3, 15 | commit-mode only; the hidden scoring rerun always runs in full. |
| **Report-cell / figure cells** (Figure 11, Picture, linalg print, `FIELD={}`, `_NNET_NOTEBOOK`, `_UNIQ_NOTEBOOK`, `TEST_SIGNATURE`, fonts/colours) | hbnothave 1/44, rishabh 2/52, listenj 2/3/4/15/21, mohit 10/11/12/28/43 | display only, or notebook-size placeholders. |
| **0.500-era cells** (`MASS_PEN` table, `LIB_MAX={}`, 0.500 APEX overlay, split P5/FR, older NPX/E180X 1.0) | listenj 12-25, mohit 23-47 | older copies of stages a511 already runs in newer form (FR-after-P5 is already `RUN_FR325_AFTER_P5=True`). |

---

## 6. Caveats before spending a submission

1. **R1 is a dataset dependency.** `ENABLE_EXTLIB2=True` does nothing unless `nakhun/casmi26-extlib2`
   (`ext2_meta.parquet`, `ext2_offsets.npy`, `ext2_mz_flat.npy`, `ext2_in_flat.npy`) is mounted; the guard at
   `ours_cells.py:2608` fails *silently* to A/B. Check `/kaggle/input` before reading a null result as evidence.
   Our a511 already names that dataset in the cell text, so it is probably attached, but "probably" is not a test.
2. **R1+R2 are one experiment, not two.** The promotion set is monotone in `gate_tau`: apply both or neither.
   Splitting them wastes a slot.
3. **The claims in these notebooks do not replicate.** The same author line claimed 0.510 for `p510` and measured
   0.503 on our account. A 0.518/0.520 title is not evidence that these knobs are worth +0.007.
4. **Score noise.** Public noise ≈0.002, tie line ≈0.008 (prior report). Only R1+R2 (rank-1 capable) has a
   plausible route to a ≥0.004 move; R4-R10 have to move dozens of tail answers to be visible at all.
5. **Do not copy whole cells.** `a511-nist`'s E180X/VT/NPX cells are newer than every ref's; the whole-cell
   rewrites in `hbnothave`/`jtheyogi` would silently downgrade stages (e.g. the VT rewrite re-introduces
   `ENABLE_VT` + config-hoist plumbing a511 does not use). The replace strings in §4 are the safe form.
