# BLEND — can the 0.514 line and the 0.487 / 0.480 lines live in one notebook?

**Verdict: NO-GO.**

There is nothing to blend. `kaggle/p514-kz`, `kaggle/p487` and `kaggle/nn480` are not three pipelines — they are
**one frozen pipeline plus three different overlay stacks**, and the 0.514 stack is a superset of the other two. On a
leak-free bench the two rank-1 rules are not complementary either: they disagree on 30 % of molecules and the better
arm is right in 87 % of those disagreements, so every realizable blend is dominated by one of its own inputs. Time is
not the blocker (p514-kz uses ~3–5 h of the 9 h limit, and a blend cell costs seconds); the blocker is that the second
list does not exist.

Three numbers carry the verdict:

| claim | evidence |
|---|---|
| same candidate generator | `FROZEN_B64` in all three notebooks: 498,308 chars, sha256 `2a0cb5f6…` — **identical** |
| 0.514 ⊇ 0.487 | p514-kz shares **12 code cells byte-identically** with p487, incl. the 109,150-char `romanrozen` reranker cell; p487's only unique cells are a reader table and an *older* APEX overlay (11,257 vs 14,711 chars) |
| 0.514 ⊇ 0.480 | both ship the same neural checkpoint (`final_model.pt` sha256 `44436b2d…`); p514-kz already reranks with a **3-checkpoint neural ensemble** (weights 0.125 / 0.375 / 0.15, 6,000 s budget) |

A blend cell would blend the notebook with itself. Everything below is the working, with numbers.

---

## 0. What the three "lines" actually are

| | p514-kz (0.514) | p487 (0.487) | nn480 (0.480) |
|---|---|---|---|
| frozen pipeline | `FROZEN_B64` sha `2a0cb5f6…` | **same** | **same** |
| neural checkpoint | `final_model.pt` sha `44436b2d…` | — | `final_model.pt` sha `44436b2d…` |
| rank-1 machinery | mass rule + APEX(tier2) + VT-2 neural + ICE/GL fusion | mass rule + APEX | neural ensemble cell |
| `V8` flag (reranker) | `'MASS'` → **reranker OFF** | `'MASS'` → **reranker OFF** | n/a |
| code cells | 26 | 16 | 15 |
| cells shared with p514-kz | — | 12 | 6 |

Two consequences that matter for the task as written:

1. **"The 0.487 LightGBM isomer reranker" is not what scores 0.487.** The reranker cell (`V8='RR'`) is shipped but
   switched off in *both* notebooks — `HANDOFF.md:166233`: "RR8 cell is shipped but switched off (`V8='MASS'`)
   everywhere". The 0.487 is the frozen pipeline + mass rank-1 rule + APEX. The 0.514 is that plus nine more overlays.
2. **The 0.480 neural ensemble is already inside 0.514.** `HANDOFF.md` line 984 attributes "+0.013 to +0.023" to
   "second engine with RRF"; that step is the VT-2 neural rerank, which p514-kz runs on every molecule.

So the only genuinely *unused* second engine in the notebook is the disabled reranker. That is what section 3 measures.

---

## 1. Runtime budget on the hidden rerun (400 molecules, T4) — part 1

No p514-kz kernel log exists locally (searched the repo and `%TEMP%`; the notebook's 30 cells carry **zero** saved
outputs). The budget is therefore reconstructed from three real sources: the frozen pipeline's own **papermill
durations** (decoded from `FROZEN_B64` → `analysis/deepseek/work/kz_frozen.txt`), the 12-molecule commit logs in
`analysis/deepseek/work/cpu_timings.txt` / `stage_times.txt`, and the notebook's own budget constants.

### 1a. The frozen pipeline, measured

Its own recorded run (12 molecules, T4, 2026-10-23) is **1,436 s = 23.9 min**, of which:

| frozen cell | stage | s |
|---|---|---|
| f32 | Engine 2 · two rankers (774,943-structure pool) | 656.8 |
| f41 | ICEBERG + GLACIER forward models (budget 300 on a commit) | 201.3 |
| f34 | PubChem channel (105.9 M keys) | 124.2 |
| f54 | execution receipt / dataset audit | 92.2 |
| f36 | Engine 1 · library, pool, spectrum cache | 90.6 |
| f39 | Engine 1 · candidate lists | 64.2 |
| f37 | Engine 1 · models and rankers | 52.4 |
| f45/f48/f49/f52 | fusions, metric audit, overlays | 44.6 |
| rest | bootstrap, data, EDA | ~109 |

On a **scoring rerun** the two budgets in that cell are `ICE_BUDGET=5400` and `GL_BUDGET=4000`
(`kz_frozen.txt:372302`). Measured T4 throughput is 41.56 pred/s (ICEBERG) and 85.9 pred/s (GLACIER); 400 molecules
need ≈53,300 ICE jobs and ≈28,600 GL jobs ⇒ **ICE ≈ 1,281 s, GL ≈ 676 s** — both finish *under* their caps, so that
cell costs ≈33 min, not 2.6 h. (The cap only bites on CPU.)

### 1b. The p514-kz overlay stack — caps vs measured

| # | cell | stage | cap (s) | measured / derived at 400 mols |
|---|---|---|---|---|
| 1 | c10 | frozen pipeline (subprocess) | — | ~25 min fixed + marginal + 33 min ICE/GL ⇒ **~45–60 min** |
| 2 | c16 | mass rank-1 rule | — | seconds |
| 3 | c16 | `romanrozen` reranker | 1,800 | **off** (`V8='MASS'`) |
| 4 | c18 | APEX dual-band library promotion | — | seconds–1 min |
| 5 | c20 | p5tail Engine-1 rerun (+900 s merge reserve) | 5,400 | 248 s at 12 mols (`timings["36"]=127`) ⇒ **~1.2 h** |
| 6 | c21 | FR 3–25 | 2,400 | 0.7 s / 20 mols dry ⇒ **~15 s** |
| 7 | c22 | APRIOR | 1,500 | 9.9 s / 20 mols ⇒ **~50 s** |
| 8 | c23 | UNIQ (+1,200 s fp runner) | 1,800 | 26 s at 400 queries ⇒ **~35 s** |
| 9 | c24 | NPX | 1,200 | **~30–60 s** |
| 10 | c25 | NPF | 1,200 | **~30–60 s** |
| 11 | c26 | E180X | 900 | **~60 s** |
| 12 | c27 | VT-2 (virtual tier + 3-scorer neural) | 6,000 | 77 s at 12 mols ⇒ **~2,200 s** |
| 13 | c29 | ICE fusion | 1,500 | **1,281 s** |
| 14 | c29 | GLACIER fusion | 1,500 | **676 s** |

**Best estimate: 3–5 h on a T4** (arithmetic ≈ 3.0 h; `HANDOFF.md:998` records "~3–5 h on GPU" for the committed
notebook, and this one is that notebook plus overlays). **Headroom: ~4–6 h of the 9 h limit.**

The caps sum to **8.35 h of overlay alone** (960+1800+1800+5400+900+2400+1500+1800+1200+1200+1200+900+6000+1500+1500),
which is why the notebook is full of session guards, not because it needs that long:

| guard | value | meaning |
|---|---|---|
| `RR8_LIMIT_SECONDS` | `9h − 1800` = 8.5 h | never *start* a step past 8.5 h |
| c11 | 8.55 h | PARALLAX skipped |
| c13 | 8.65 h | provenance budget `min(960, left−180)` |
| c27 (VT) | `8.75h − 900` | overlay budget clipped |
| c29 (fusion) | `8.75h − 300` | ICE/GL budget clipped, skipped below 120 s |

### 1c. CPU (12 h limit)

From `analysis/deepseek/cpu_risk.md`, re-checked against the same frozen blob: the fusion's ICE runner is
CPU-capable but measures **1.8 pred/s on 4 cores** vs 41.56 on a T4 (23×). The 1,500 s fusion budget then covers
≈2,700 of 53,300 jobs ≈ **20 of 400 molecules (~5 %)**; the frozen pipeline's 5,400 s ICE covers ≈18 %; GLACIER
covers ≈33 %. Wall time fits (~5.4–8.7 h of 12 h) but the *result* is a partial fusion worth ~0.511–0.512, never
0.514. Also: the submitted CPU twin crashes outright on `neural_scores.py:21` (`assert torch.cuda.is_available()`),
which is a separate, already-documented bug.

**Time is not what blocks a blend.** The two fusion stages cost 33 min; a cell that reads two saved 25-item lists and
rank-averages them costs ~1 s.

---

## 2. Complementarity — part 2

Two leak-free panels. Everything below is **rank-1 on lists that already contain the truth**; no NIST data, no
competition labels, no Kaggle.

### Panel 1 — `work/isobench/bench.json` (1,475 molecules, 6 libraries, 31 popularity-ordered candidates)

* Arm **A** = the 0.514-style list: `gl_fuse.rerank_multi(smis, None, 1/(i+1), formulas, [metfrag, glacier],
  [0.5, 0.5], min_covered=2)` — the kz fusion cell's literal arithmetic, with MetFrag-lite standing in for ICEBERG.
* Arm **B** = the 0.487-line proxy: LightGBM LambdaRank over per-candidate features, **leave-one-library-out**
  (`analysis/isobench/ltr_bench.py`, `ltr all features`). Note this is the *bench* reranker, not the shipped
  `_RR8_MODEL_Z` booster, which is weaker (no e1/e2/top5/neutral-loss features).

| subset | n | A top-1 | A MRR | B top-1 | B MRR | A wrong · B right | A right · B wrong | oracle union | oracle − best | best realizable |
|---|---|---|---|---|---|---|---|---|---|---|
| ALL | 1,379 | 0.4612 | 0.6275 | **0.6817** | **0.7791** | 360 | 56 | 0.7223 | **+0.0406** | z+2.0·B = 0.5301 |
| CLEAN (truth ∉ MassSpecGym) | 389 | 0.2828 | 0.4606 | **0.4859** | **0.6288** | 97 | 18 | 0.5321 | **+0.0463** | z+2.0·B = 0.3316 |
| NOT_TRAIN (truth ∉ MSG train) | 534 | 0.3652 | 0.5377 | **0.5693** | **0.6952** | 133 | 24 | 0.6142 | **+0.0449** | z+2.0·B = 0.4139 |

n = 1,379 not 1,475: `ltr_bench.prepare()` drops 96 molecules whose truth has no popularity value (the leak guard).

**The oracle gain over the better arm is +0.041 / +0.046 / +0.045 — under the +0.05 gate on all three subsets.** And
it is unreachable anyway: the disagreements are 87 % one-sided (360:56), so no fixed weight can mine them.

Realizable blends, ALL subset (top-1 / MRR / fix:break vs the better arm):

| blend | top-1 | MRR | fix:break |
|---|---|---|---|
| RRF k=60 | 0.5453 | 0.6924 | 5 : 249 |
| RRF k=20 | 0.5453 | — | — |
| z(A) + 0.25 z(B) | 0.4286 | 0.5728 | 3 : 408 |
| z(A) + 1.00 z(B) | 0.4336 | 0.6305 | 3 : 401 |
| z(A) + 2.00 z(B) | 0.5301 | 0.6937 | 4 : 269 |

Every blend lands **0.13–0.25 top-1 below arm B alone**. Paired bootstrap, B − A: ΔMRR **+0.1515** [+0.1351, +0.1684],
Δrank-1 **+0.2204** [+0.1943, +0.2473]. This is dominance, not complementarity.

Ladder on the same bench — worth knowing before anyone tunes the fusion cell instead:

| rank-1 rule | top-1 | MRR |
|---|---|---|
| popularity order only | 0.4286 | 0.5439 |
| **kz fusion [0.5, 0.5]** | 0.4612 | 0.6275 |
| global z(pop) + 1.5 z(GLACIER) + 0.5 z(MetFrag) | 0.6091 | 0.7084 |
| LOO reranker | 0.6817 | 0.7791 |

The kz cell is worth **+0.033 top-1 over the bare popularity list** — the `1/(i+1)` base is z-scored alongside the two
models at λ=0.5 each, so the two forward models together get exactly the weight of the rank prior. That is the
"deliberately timid" arithmetic `p514_diff.md` already described, and it is why the cell moved the board by +0.003
rather than the bench's +0.03.

### Panel 2 — `work/r1bench/bench_mix.json` (3,000 timsTOF holdout molecules, truth + 30 rivals)

This is the only panel with two *genuinely independent* engines and the hidden test's instrument. Molecules are in the
10 % molecular holdout of the sanpier model, so `best_validation_model.pt` never saw them; all 2,748 scored truths are
outside MassSpecGym entirely (Enveda in-house structures). The candidate order on this bench is truth-first by
construction, so the 0.514 *rank prior* cannot be replayed here — only engine-vs-engine.

* Arm **A** = GLACIER stock (the 0.514 line's forward model), z-scored.
* Arm **B** = the sanpier neural `best_validation_model` (the 0.480 line's engine), z-scored.

| | top-1 | MRR |
|---|---|---|
| A · GLACIER | **0.6383** | 0.7726 |
| B · neural | 0.3362 | 0.5228 |
| oracle union | **0.7256** | — |

| | value |
|---|---|
| A wrong · B right | 240 |
| A right · B wrong | 1,070 |
| oracle − best | **+0.0873** (95 % CI +0.0771 … +0.0979) — **meets the +0.05 gate** |
| best realizable: z(A) + 0.25 z(B) | top-1 **0.6554** (+0.0171), MRR **0.7847** (+0.0121), fix:break 58 : 251 |
| RRF k=60 | top-1 0.5873 (−0.051), MRR 0.7298, fix:break 102 : 482 |

So the gate is met **only where the two engines are independent**, and there the realized gain is **+0.017 top-1 /
+0.012 MRR** — which is exactly the public-history "+0.013 to +0.023" for a second engine with RRF, and exactly what
p514-kz's VT-2 cell already does (weights 0.125 / 0.375 / 0.15). RRF itself *loses* here; a small weighted z-blend is
the only thing that works.

---

## 3. Why the gate fails for the pair being asked about

The task's gate is "oracle gain ≥ +0.05 top-1 **and** time fits". Time fits (§1). Oracle gain does not, on the pair
that can actually be built:

* **isobench (same pipeline, two rerankers):** oracle − best = +0.041 / +0.046 / +0.045 on ALL / CLEAN / NOT_TRAIN.
  Under the gate, and the realized blends are 0.13–0.25 top-1 *worse* than the better arm.
* **r1bench (independent engines):** oracle − best = +0.087, gate met — but the better engine is GLACIER, the neural
  half is already in the notebook, and the realized gain is +0.017.

And the offline numbers have a track record of not transferring. `HANDOFF.md:166051`: the same reranker family scored
0.596–0.686 MRR offline and **lost 0.054 on the LB** (`rr8full` 0.455 vs 0.511); `HANDOFF.md:108260`: "RR8 was +0.06
offline but ~+0.001 LB". A +0.04 offline oracle that is unreachable in a blend, on a bench that has already lied by
0.06 in this exact direction, is not a reason to spend a submission.

---

## 4. If you insisted: the blend cell, and what it would do

Not recommended, but for the record — this is the only design the data supports, and its expected result is a loss.

**Engine:** rank-average (RRF, k=60) of the two finished 25-item lists, applied after c29, written to
`submission.csv` with the notebook's own `_v8_check` multiset guard.

```python
# cell 30, after the ICE/GL fusion cell. ~1 s. No model, no GPU, no budget.
K = 60.0
_a = [s.split(';') for s in pd.read_csv(ROOT / 'submission_before_fusion.csv').smiles]
_b = [s.split(';') for s in pd.read_csv(ROOT / 'submission.csv').smiles]   # kz list
rows = []
for mid, la, lb in zip(SAMPLE_IDS, _a, _b):
    sc = {}
    for r, s in enumerate(la): sc[s] = sc.get(s, 0.0) + 1.0 / (K + r + 1)
    for r, s in enumerate(lb): sc[s] = sc.get(s, 0.0) + 1.0 / (K + r + 1)
    order = sorted(sc, key=lambda s: (-sc[s], la.index(s) if s in la else 99))
    rows.append((mid, ';'.join(order[:25])))
```

**Weight:** none — RRF is the only setting with no free parameter. If a weighted z-blend is preferred, the bench
optimum is `z(A) + 2.0 z(B)`, i.e. the reranker at 2× the fusion.

**Expected effect (measured on the panels above):**

| panel | better input | RRF blend | delta |
|---|---|---|---|
| isobench ALL | 0.6817 | 0.5453 | **−0.136** |
| isobench CLEAN | 0.4859 | 0.3342 | **−0.152** |
| r1bench | 0.6383 | 0.5873 | **−0.051** |

It loses on all three. The z-blend at 2.0 is −0.152 / −0.154 / +0.017. **Do not ship this.**

---

## 5. "If no saved ranked lists exist, which are cheapest to make?"

None are needed for this pair, and that is the point: p514-kz and p487 both emit lists from the *same* `FROZEN_B64`
with the same data, so their candidate **sets** are identical by construction and only the overlay orderings differ.
Any "two-list blend" of these two would be a reordering of one list against itself.

If the goal is a genuine two-list blend, the cheapest real artefacts would be:

1. **Already on disk, free:** `work/klogs/casmi26-nn480-v2np/submission.csv` (0.480 line) and
   `work/out_base_v29/submission.csv` (0.511 ancestor) — 400 rows each, but only **12 usable molecules** (the rest are
   commit placeholders) and no truth, so they can measure *disagreement* but not *gain*.
2. **Cheapest real list pair:** one commit run of each candidate line (≈20–25 min GPU each), which yields 12 usable
   molecules — too small to resolve ±0.05.
3. **The only sufficient pair:** two completed scoring reruns' `submission.csv`. Those exist only inside the rerun and
   we have no Kaggle access here, which is exactly why `HANDOFF.md:1476` dropped the p505+p510 rank-average.

---

## 6. What is actually worth doing instead

Ranked by (evidence × cheapness), all cheaper than a blend cell:

1. **Nothing, for the blend.** Spend the remaining submissions on overlays with LB evidence, not offline reranker
   arithmetic — every offline reranker gain in this repo's history has failed to transfer (0.596 → 0.455; +0.06 →
   +0.001; +0.033 → −0.054).
2. **The one unexploited knob is a flag, not a cell.** The reranker is wired, capped (1,800 s), self-checked, and
   switched off in *both* notebooks. `V8='BOTH'` costs one character and no new code. But `rr8full` already tested the
   full-window variant at **0.455** on the LB, so the prior is strongly negative — this is a "we have already paid for
   this answer" item, not a lead.
3. **The largest measured headroom is inside the fusion arithmetic, not between engines.** On the bench the kz cell
   (0.4612) is 0.148 top-1 below a plain global z-blend of the same three signals (0.6091). The catch is that the
   bench's candidate groups are 31 rivals while the real lists are dominated by one 25-member same-formula group
   (`work/p514_frozen.txt`: rank 1 and rank 2 share a formula on 94–100 % of molecules), so slot-preserving and global
   reordering nearly coincide on the real lists and the bench overstates the gap. Worth one cell-level ablation, not
   a pipeline blend.

---

## 7. Method, leak status, caveats

* **Panels.** `work/isobench/bench.json` (1,475 molecules, 6 public MS/MS libraries, popularity-ordered same-formula
  rivals) and `work/r1bench/bench_mix.json` (3,000 enveda-180 timsTOF holdout molecules, 30 rivals each). Both are
  built from public library annotations; no NIST rows, no competition labels, no hidden-test structure.
* **Leak control.** Panel 1 is reported on three subsets: ALL, `NOT_TRAIN` (truth has no MassSpecGym *train* row, i.e.
  GLACIER was never fitted to it) and `CLEAN` (truth absent from MassSpecGym under any fold). Panel 2's truths are all
  outside MassSpecGym (2,748/2,748). GLACIER scores are stock, never our ft2 checkpoints. Rivals can still carry MSG
  contamination (7.9 % of isobench rivals), so the CLEAN subset is the honest one and it is the *smallest* — n=389.
* **What the bench cannot see.** It scores rerankers on a shared candidate list. It cannot see the lines' real
  differences — candidate generation, list length, the 25-item cap, overlay insertion, or the hidden test's class mix.
  Its ordering of *pipelines* is therefore not trustworthy; only its ordering of *rerankers on one list* is. This is
  the `stack.md` caveat, and it is why §3 refuses to promote arm B's 0.68 into a pipeline recommendation.
* **MRR convention.** Pessimistic ties (`eval_bench.rr`), matching the panel and `p514_diff.md`. MRR@25.
* **Bootstrap.** Paired, 10,000 resamples over molecules, `numpy.random.default_rng(0)`.
* **Reproduce.** `python analysis/deepseek/blend_bench.py` → `analysis/deepseek/work/blend_bench.json` (all panels,
  CIs, fix/break counts). Helper scripts: `blend_pmtimes.py` (frozen papermill durations), `blend_cells.py` (shared
  cells), `blend_blob.py` (embedded blob hashes), `blend_cov.py` (scorer coverage).
* **Known gaps.** No 400-molecule log of p514-kz exists locally, so §1 is a reconstruction, not a measurement; the
  weakest link is the per-molecule scaling of the p5tail Engine-1 rerun (248 s at 12 molecules → ~1.2 h at 400, capped
  at 1.5 h). GLACIER covers only 78.8 % of isobench candidates, which handicaps both arms equally but not identically.
