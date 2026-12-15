# P514 — the public 0.514 line (ICEBERG 2.1 + GLACIER), diffed, ranked, and what to try next

Read: the six notebooks in `ref_notebooks/p514/`, our `kaggle/a511-nist/casmi26-a511-nist.ipynb`, the fusion
machinery (`ext/ahmedberatozer__casmi26-*/{fuse.py,gl_fuse.py}`), the 78-arms history (`work/p514_arms.md`), the
leak-free isomer bench, and our own submission lists.

**Number key.** `board` = a public leaderboard score. `bench` = measured locally here, no truth leakage, but on a
**proxy candidate list** (PubChem tier ordered by the popularity prior; re-scorers are GLACIER-stock and a
MetFrag-lite stand-in for ICEBERG, not the real model). `list` = a property of our own candidate lists, no truth used.

---

## Verdict

1. **The 0.514 is one cell, and the cell is deliberately timid.** kz = our 0.511 pipeline + a 16 k-char fusion cell
   (notebook cell 29 / last code cell). With `lambdas = [0.5, 0.5]` the two forward models get exactly the weight of
   the `1/(i+1)` rank prior, so the fusion only reorders a group when the models' within-group z-gap beats the rank
   prior's z-gap. Whole-cell value: **+0.003 board** (0.511 → 0.514, one net molecule).
2. **Only the lambdas are live.** Everything else in that cell is closed by measurement: rank-1 lock **−0.0251**
   (bench), flat base **−0.0921**, `min_covered` 2→3 **±0.0000**, one scorer alone **−0.0222 / −0.0329**, and the
   ICE input's `covered_only=False` is a no-op. The GL policy already has a **+0.008 board arm** for the current
   `[M+H]+`-only setting. The 1500 s budgets are not binding at 400 molecules.
3. **The six notebooks are two families, not five variations.** Family A (kz, 78-arms, e120) is the 0.511 line with
   the same 76-line fusion code (kz ships a guarded 16 k-char rewrite of it) and `λ = 0.5/0.5`, rank 1 movable —
   that is the code that scores 0.514. Family B (exp365/367/369) adds a **NLC stage** and raises λ
   (0.65/0.65, 0.60/0.60, 0.35/0.65) with **rank 1 locked**;
   exp367/369 also hardcode `NPX_LAM=0.38`, while exp365 only *claims* 0.38 — its own config cell sets 0.35, so it
   runs 0.35. Family B's higher λ is therefore confounded with NLC, and its lock gives away the one paid swap; but
   exp365 is otherwise our exact base, which makes it the closest existing evidence for raising λ alone.
4. **The rank-1 lock is the biggest self-inflicted loss in Family B.** On our own lists rank 1 and rank 2 share a
   molecular formula in 110/117 molecules (94%); locking rank 1 removes exactly the rank-2→rank-1 decision that
   pays half an MRR point on that molecule. Bench price of the lock: −0.0251 MRR, −47 rank-1, all 50 fixes in the
   unlocked arm are killed by the lock.
5. **Where the gain can come from: λ.** The bench is monotone in the λ sum and consistently prefers the GLACIER
   side; the best measured arm is 6× better on rank-1 fixes than breaks (+156/−25). No notebook uses λ > 0.65 or a
   split with an override. That is the only untried, evidence-backed axis left in this cell.
6. **Honest ceiling.** The fusion is worth +0.002–0.003; a λ change plausibly moves one molecule (±0.004). The gold
   line (0.529) is ~4 molecules away and is not reachable from this cell alone.

---

## 1. Ranked tests (up to five, each ONE change, on kz)

All five are the **same single line** in kz's fusion cell. Verified by `analysis/deepseek/p514_pairs.py`:
`old` occurs **exactly once** (notebook cell 29, code-cell index 25), and each `new` occurs **0** times.

```
old:  [0.5, 0.5], top_n=25, min_covered=2)
```

The actual call is
`rerank_multi(_top25, None, _base_scores, _fms, [_ice_out.get(_mid, {}), _gl_out.get(_mid, {})], [0.5, 0.5], top_n=25, min_covered=2)`,
so **position 1 is ICEBERG (ice) and position 2 is GLACIER (gl)**.

| rank | exact `new` | λ sum | why it should help | evidence |
|---|---|---|---|---|
| **1** | `[0.65, 0.65], top_n=25, min_covered=2)` | 1.3 | Smallest step off the no-op regime that still requires *both* models to agree against the ranker, so a single noisy model cannot demote our 0.514 leader. Two of the three Family-B notebooks sit at this λ (0.60 and 0.65) — but both with rank 1 locked and NLC on; nobody has tried it alone on kz's base. | bench MRR 0.5882 → **0.6012** (+0.0130), rank-1 646 → 675 (+29), +89 fixed / −13 broken. |
| **2** | `[0.5, 0.85], top_n=25, min_covered=2)` | 1.35 | Adds the split direction that both the bench and exp369 prefer: GLACIER is the load-bearing scorer (GL-only 0.5660 vs stand-in-only 0.5553), so weight it above ICEBERG while keeping the sum just over 1. | bench **+0.0218 MRR**, rank-1 693 (+47), +108 fixed / −14 broken. exp369 keeps λ GL-heavy (`[0.35, 0.65]`) but at sum 1.0 and with the rank-1 lock. |
| **3** | `[0.5, 1.0], top_n=25, min_covered=2)` | 1.5 | Same axis, stronger: if #2 keeps its sign, this says how far to go before the prior stops mattering. | bench **+0.0281**, rank-1 +61, +129 / −21. No notebook uses any λ ≥ 1.0. |
| **4** | `[0.5, 1.25], top_n=25, min_covered=2)` | 1.75 | Upper bracket, and the only *mechanism* change left: λ > 1 lets **one** model (GLACIER) override the ranker inside a group. Best fix:break ratio of every variant; only `[0.5, 1.5]` scores a hair higher, with a worse ratio. | bench **+0.0356**, rank-1 +84, **+156 fixed / −25 broken** (6.2:1; `[0.5, 1.5]` is +167/−34 = 4.9:1). Highest risk: it can demote a rank 1 on a single model's say-so. |
| **5** | `[0.35, 0.65], top_n=25, min_covered=2)` | 1.0 | The control: same GL-heavy split, sum unchanged, so nothing new can be overridden — it isolates "GLACIER deserves more weight" from "the models should outweigh the prior". Exactly exp369's pair minus its rank-1 lock. | bench **+0.0064**, rank-1 +13, +64 / −4. Cheapest, lowest variance. |

Read the list as a calibration sweep on one knob, not five independent ideas: **if you can run one, run #1; if two, #1
and #2; the ladder 1→2→3→4 finds the optimum λ sum, and #5 tells you how much of any gain is just reweighting.**

The bench says the direction is "let the models bite harder", and the split says "on the GLACIER side"; the board has
no λ evidence beyond 0.5/0.5. But the bench's base order is the popularity prior, far weaker than our 0.514 list, so
it *over*-rewards every λ increase: treat the sizes as an upper bound and the ordering as the signal.

Closed alternatives, with the number that closes them (do not spend a submission):

| candidate | why not |
|---|---|
| rank-1 lock (Family B) | bench −0.0251, −47 rank-1; it deletes the paid swap |
| `min_covered` 2→3 | bench ±0.0000 (it can only *disable* groups) |
| `_base_scores` flat | bench −0.0921 |
| drop ICEBERG or GLACIER | −0.0329 / −0.0222; the fusion needs both |
| window 25→40 (exp367) | bench `top_n=40`: rank-1 644 vs 646, i.e. the gain sits outside rank 25, where the metric stops; and it is 3 edits, not 1 |
| GL policy `H1N1`→`AS355`/`N1` | board arm 56789923: `[M+H]+`-only **+0.008** over the union input on this lineage |
| ICE `covered_only=True`→`False` | `fuse.build_ice_input` only drops spectra the runner skips anyway → no new scores |
| runner budget 1500 s → higher | measured GLACIER throughput on a T4 is 74–101 predictions/s (local logs); 400 molecules × 25 candidates is ~1–2 min, not 25 min |
| NPX / NLC / VT / RR8 knobs | closed areas (and NLC/VT/NPX are Family B's base, not kz's) |

---

## 2. The six notebooks, cell by cell

| notebook | code cells (chars) | fusion cell | λ `[ice, gl]` | window | `ice_candidates` / `rerank` `top_n` | `min_covered` | rank 1 | `NPX_LAM` | `NLC` | GL input | base | score claimed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **kz** `casmi26-0-514-exp355-ice-gl-guarded-h1n1` | 26 (976,063) | c25, 16,259 ch, guarded rewrite | `[0.5, 0.5]` | `_cands[:25]` | 25 / 25 | 2 | movable | 0.35 | none | `ICEGL_GL_POLICY='H1N1'`: real `[M+H]+` only, `[M+NH4]+`/`[M-H2O+H]+` proxies only when a molecule has no real `[M+H]+` | `1/(i+1)` | title "0.511 bedrock + fusion"; cell comment "exp355 (LB 0.514) … +0.003 over exp353 (0.511)" |
| **78-arms** `casmi26-0-514-what-moved-the-board-78-arms` | 26 (964,093) | c25, 4,289 ch / 76 lines, byte-identical to e120's cell (the original un-guarded exp355 cell) | `[0.5, 0.5]` | `[:25]` | 25 / 25 | 2 | movable | 0.35 | none | the ICE `_items` (`build_ice_input(covered_only=True)`) is passed to both runners — kz calls this `AS355` | `1/(i+1)` | **0.514 board**, sub 59176352; 210 submissions, 78 one-knob arms; 0.514 = rank 172/6,414, gold 0.529, 301st 0.512 |
| **e120** `casmi-e120-verbatim-aditya-0514-icegl` | 26 (964,093) | same 76-line cell | `[0.5, 0.5]` | `[:25]` | 25 / 25 | 2 | movable | 0.35 | none | as 78-arms | `1/(i+1)` | verbatim copy of the 0.514 code; no separate claim |
| **exp365** `casmi26-exp365-parent512-icegl065-r1lock` | 33 (941,055) | c32 | `[0.65, 0.65]` | `[:25]` | 25 / **24**, on `_top25[1:]` | 2 | **locked** | **0.35** (title says 0.38; c00 sets 0.35, c21's 0.38 is only a default) | yes: `NLC_ON=True, NLC_W=1.0, NLC_RANK1=False` | as 78-arms | `1/(i+1)` | title "parent512 + NPX 0.38 + NLC (R2-25) + ICE+GL 0.65 (R1 locked)" — **the NPX 0.38 never takes effect**; no numeric claim |
| **exp367** `casmi26-exp367-0514-top40-lam06` | 27 (976,707) | c26 | `[0.60, 0.60]` | **`_cands[:40]`** | **40 / 39**, on `_top25[1:]` | 2 | **locked** | **0.38** (hardcoded) | yes: `NLC_ON=True, NLC_W=1.0, NLC_RANK1=False` | as 78-arms | `1/(i+1)` | title "Exp356 … 0.511 + NPX 0.38 + NLC + ICEBERG/GLACIER (R1 Locked)" — no numeric claim; **name/content mismatch**: window is 40 but the rerank only covers ranks 2–40 |
| **exp369** `casmi26-exp369-0514-nlcr1-gl065` | 27 (976,706) | c26 | `[0.35, 0.65]` | `[:25]` | 25 / 24, on `_top25[1:]` | 2 | **locked** | **0.38** (hardcoded) | yes: `NLC_ON=True, NLC_W=1.0, NLC_RANK1=True` | as 78-arms | `1/(i+1)` | same title as exp367, different λ and `NLC_RANK1=True` — no numeric claim |

Family B (exp365/367/369) is the only family with the **NLC** cell, and only exp367/369 raise `NPX_LAM` to 0.38.
exp365's config cell is byte-identical to ours (106/106 lines, jaccard 1.00), i.e. apart from NLC and the locked
fusion it is the same codebase as our a511-nist — which makes it the cleanest existing evidence for λ = 0.65/0.65.
It also shows why "the later notebooks score better" is not the reading: they mix three changes (NLC, λ, lock) and
only one of the three (NLC) has never been measured here.

Two things every notebook agrees on, so they are not knobs: `_base_scores = [1/(i+1)]` and `min_covered=2`. Budgets
are 1500 s in all six (kz wraps them in a session guard; the others pass literals).

---

## 3. kozykappa vs our a511-nist

Ours: 55 cells, 31 code, 913,050 chars. kz: 26 code cells, 976,063 chars. kz deletes our figure/analysis cells and
adds the fusion cell; code-wise the map is 1:1 apart from three differences.

| ours | kz | sim | what differs |
|---|---|---|---|
| c05–c11 pinned sources, machinery, imports | c04–c10 | 0.93–1.00 | identical (same `materialise_sources`, same runner) |
| **absent** | **c13, 109,150 ch** | ours c12 at 0.09 | kz embeds romanrozen's **RR8** learned same-formula isomer reranker (`_RR8_FEATURES`, `_RR8_OVERLAY`, `_RR8_MODEL_Z`). It is **off** in kz: `V8='MASS'` → `RR8=False`. Closed area; noted for completeness only. |
| c12 v8 mass prior | c12 + c11 | 0.57 | kz splits the dual-mode consensus cell out of the same stage |
| c13–c24 (N-1c, D-L1, NLC, ExtLib, P5, FR3-25, APRIOR, UNIQ, NPX, NPF, E180X) | c14–c23 | 0.36–1.00 | same stages, same order, same knobs |
| c21 NPX | c21 | 0.34 | ours reads `globals().get(...)` defaults (`NPX_LAM=0.35`); kz hardcodes the same values and adds `HAL={"F","Cl","Br","I"}` — **no behavioural difference** |
| c30 VT tier (62,190 ch) | c24 (51,499 ch) | 0.97 | same `VT_RULE` (`kmax=1, c1=1.5, fill=[3,8], cmp1=True`), same `VT_CFG['W_LP']=0.25`, same `BUDGET_S=6000`. **One real difference:** kz's `VT_CFG['NEURAL']` carries a **third entry**, popwenman's `v80` via `OURS_BUNDLE/final_model.pt` at **0.15** (ours has two, 0.125 + 0.375), and kz accepts absolute paths for it. The 78-arms arm C45 measured exactly that addition at **+0.000 board** (59071343, 0.511 on 0.511). |
| **absent** | **c25 fusion cell** | — | the whole 0.514 delta |

So: **kz ≈ our a511-nist + a disabled RR8 module + one board-neutral VT scorer + the fusion cell.** Our VT2 patch
(accepted, now on Kaggle) changes ours c53, which kz does not contain.

---

## 4. The fusion cell in 10 lines

1. It runs **last**, on the finished `submission.csv`, after every other stage has written its answer.
2. For each molecule it takes **ranks 1–25**, computes an RDKit formula per candidate, and keeps formulas that occur
   ≥2 times (`ice_candidates`); the *sets and positions* are fixed, only the order inside a formula group can change.
3. ICEBERG's input is `build_ice_input(covered_only=True)` = `[M+H]+`/`[M+Na]+` positive spectra; GLACIER's input is
   `_fw_gl_items(..., 'H1N1')` = real `[M+H]+` only, with `[M+NH4]+`/`[M-H2O+H]+` relabelled as `[M+H]+` proxies only
   for molecules that have no real `[M+H]+`.
4. Both models run as subprocesses (`run_ice`, `run_gl`), GPU if `torch.cuda.is_available()` else CPU, each capped at
   **1500 s**, clipped (never raised) by an **8.75 h session guard**; a runner with <120 s left is skipped.
5. `rerank_multi(..., [1/(i+1)], ..., [ice, gl], [0.5, 0.5], top_n=25, min_covered=2)`: per formula group,
   `fused = z(1/(i+1)) + 0.5·z(ice) + 0.5·z(gl)`, all z's computed within the group, uncovered members z = 0.
6. **Rank changes:** a member moves only if its fused value beats the current occupant's. For a 2-member group the
   rank prior's z-gap is exactly 1.4142 and a scorer's z-gap is 1.4142 when it ranks the pair the same way (0 when it
   ties), so the fused gap is `1.4142·(1 + Σ λ_k·s_k)` with `s_k ∈ {−1,0,+1}`; a pair flips iff `Σ λ_k·s_k < −1`, i.e.
   **only when both scorers oppose the current order and λ₁+λ₂ > 1**. At exactly λ sum = 1.0 the best they can do is
   cancel the prior (gap 0), and `tie_eps=1e-9` keeps the current order. Groups of ≥3 can move at any λ.
7. Its practical reach on our lists: rank 1 and rank 2 share a formula in 110/117 molecules, and the group holding
   rank 1 has ≥4 members in 115/117 (61 of them are the whole top 25), so the cell touches essentially every molecule
   — and only ever re-decides which isomer leads.
8. The tail `_cands[25:]` is appended untouched; the new file is validated (same molecules, same order, same candidate
   set) and swapped in atomically, keeping `submission_pre_icegl2.csv`.
9. **Skip paths:** no `gl_runner.py`/`fuse.py` under `/kaggle/input` → "simulator packages not attached"; no repeated
   formula → "no multi-isomer groups"; budget < 120 s → "skipped: session guard"; no rdkit 2025.3.6 wheel / pip failure
   → runners return nothing, `reranked=0`; any exception → "fallback, submission unchanged".
10. In a **commit (non-rerun) run** it usually does nothing — exp355's log says `reranked=0/400` because the runners
    cannot build their cp312 site on that image; the +0.003 only appears in the **scoring rerun**, where the frozen
    0.465 pipeline has already pre-built `/kaggle/working/ice_site`.

---

## 5. Evidence

### 5a. Leak-free bench (proxy candidate list) — `p514_bench2.py`, `p514_bench3.py`, `p514_bench4.py`

1,387 of 1,475 bench molecules (truth + `pop`); candidates = PubChem tier ordered by `pop`, median 25 per molecule;
re-scorers `glacier` (GLACIER stock) and `metfrag` (a MetFrag-lite **stand-in** for ICEBERG). The `kz` row reproduces
`gl_fuse.rerank_multi` exactly. λ is shown as `[ice, gl]` like the call.

| variant | MRR@25 | rank-1 | fixed / broken | ΔMRR |
|---|---|---|---|---|
| **kz `[0.5, 0.5]`** | 0.5882 | 646 | +50 / −3 | — |
| `[0.65, 0.65]` | 0.6012 | 675 | +89 / −13 | **+0.0130** |
| `[0.5, 0.85]` | 0.6100 | 693 | +108 / −14 | **+0.0218** |
| `[0.75, 0.75]` | 0.6077 | 690 | +110 / −19 | +0.0195 |
| `[0.5, 1.0]` | 0.6163 | 707 | +129 / −21 | **+0.0281** |
| `[1.0, 1.0]` | 0.6194 | 721 | +155 / −33 | +0.0312 |
| `[1.25, 1.25]` | 0.6183 | 726 | +171 / −44 | +0.0301 |
| `[0.5, 1.25]` | 0.6238 | 730 | **+156 / −25** | **+0.0356** |
| `[1.25, 0.5]` (ICE-side override) | 0.5954 | 682 | +123 / −40 | +0.0072 || `[0.5, 1.5]` | 0.6249 | 732 | +167 / −34 | +0.0368 |
| `[0.35, 0.65]` (sum 1.0, GL-heavy) | 0.5945 | 659 | +64 / −4 | +0.0064 |
| `[0.65, 0.35]` (sum 1.0, ICE-heavy) | 0.5841 | 640 | +44 / −3 | −0.0041 |
| `[0.25, 0.25]` (sum 0.5) | 0.5622 | 599 | +0 / −0 | −0.0260 |
| flat base (pure model vote) | 0.4961 | 517 | +228 / −310 | −0.0921 |
| rank-1 lock (kz λ) | 0.5630 | 599 | +0 / −0 | **−0.0251** |
| `min_covered=3` (kz λ) | 0.5882 | 646 | +50 / −3 | ±0.0000 |
| GLACIER only | 0.5660 | 601 | +2 / −0 | −0.0222 |
| stand-in only | 0.5553 | 600 | +0 / −0 | −0.0329 |

\*The bench scripts pass their score dicts in the order `[glacier, metfrag]` — the reverse of kz's `[ice, gl]` — while
their printed labels were written in `[ice, gl]` order, so **the asymmetric rows in the raw `p514_bench{2,3,4}.txt`
outputs are transposed**; `p514_bench5.py` re-runs the pairs with the columns in kz's literal order and is the
artifact that matches this table (its numbers are identical to the ones above). The two fixed-sum pairs are the
cleanest evidence for the split: at sum 1.0, GL-heavy `[0.35, 0.65]` = 0.5945 vs ICE-heavy `[0.65, 0.35]` = 0.5841;
at sum 1.5, GL-heavy `[0.5, 1.0]` = 0.6163 vs ICE-heavy `[1.0, 0.5]` = 0.5962. The single-model override pays only on
the GLACIER side (`[0.5, 1.25]` 0.6238, +0.0356); the ICE-side override is weak (`[1.25, 0.5]` 0.5954, +0.0072),
barely better than simply reweighting at sum 1.0.
at sum 1.0, GL-heavy `[0.35, 0.65]` = 0.5945 vs ICE-heavy `[0.65, 0.35]` = 0.5841; at sum 1.5, GL-heavy
`[0.5, 1.0]` = 0.6163 vs ICE-heavy `[1.0, 0.5]` = 0.5962. The single-model override pays only on the GLACIER side
(`[0.5, 1.25]` 0.6238, +0.0356); the ICE-side override gains little (`[1.25, 0.5]` 0.5954, +0.0072).

### 5b. Our own lists (no truth) — `p514_frozen.py`

| file | usable | rank 1 & 2 same formula | rank-1 group is an isolated 2-mer | rank-1 group size |
|---|---|---|---|---|
| `work/out_v62-sim0_v1/submission.csv` | 117 | **110 (94%)** | 0 | 1→25, 61 molecules at 25 |
| `work/sub_casmi26-v54-check/submission.csv` | 12 (visible) | **12 (100%)** | 0 | 6–25 |
| `work/klogs/casmi26-nn480-v2np/submission.csv` | 12 (visible) | **12 (100%)** | 0 | 6–25 |

So the fusion is not a rare tie-break: every molecule's top two candidates are isomers of each other, and the rank-1
formula group is long. The cell's entire effect is *which isomer leads*, which is exactly why the rank-1 lock matters
and why λ (the weight the models get against the prior) is the live knob.

### 5c. Failure modes seen in the local fusion-era logs (`p514_logs.py`)

Nine commit-mode runs of the older v30 pipeline (`out_v51-*`, `out_v46-*`, `out_v56-*`, `out_v57-*`), all on a
**12-molecule** smoke set (`COMP /kaggle/working/smoke_comp`, `RERUN False`):

- **ICEBERG scored 0 molecules in every run** (`n_mols: 0`), while GLACIER scored 11–12 molecules / 754–772 candidates
  at **74–101 predictions/s** on a T4. In `rerank_multi` a falsy score dict is dropped, so an ICE=0 run silently
  becomes **GLACIER-only**, which the bench prices at **−0.0222**. kz prints `ice=/gl=` counts for exactly this reason.
- Because these runs are commit-mode on 12 molecules, they carry **no λ evidence**; the only real-list λ evidence is
  the board delta (+0.003 for 0.5/0.5) and the arms below.

### 5d. Board evidence from the 78-arms history

- 0.514 = sub 59176352 (exp355 verbatim), **+0.002** over the 0.512 parent-spectrum submission; kz's cell comment
  claims +0.003 over 0.511 (its own base).
- The 0.514 is rank **172 / 6,414**; 301st is 0.512, gold (22nd) 0.529, leader 0.573; 108 teams sit at 0.514.
- `GL_LAM 1.0 → 1.5` on the old 0.467 line: 0.467 / 0.467 / 0.466 / 0.466 / 0.447 — flat to worse. Different fusion
  (union-style), so it is *not* evidence against raising λ here, but it is the closest thing the board has.
- 78 one-knob arms: 5 gained >+0.002, 27 tied, 42 fell; largest gain +0.006 (extlib TAU 0.85→0.80). The arms' own
  calibration is "one molecule moving one rank is about 0.004" (on the 0.495 base), which is why "the whole fusion =
  +0.003" is one net molecule.

---

## 6. Files produced by this analysis

| file | what it does |
|---|---|
| `analysis/deepseek/p514_diff.md` | this report |
| `analysis/deepseek/p514_pairs.py` | verifies each `old` occurs exactly once and each `new` is absent |
| `analysis/deepseek/p514_bench2.py` / `p514_bench3.py` / `p514_bench4.py` / `p514_bench5.py` | bench sweeps (λ sum, split, veto regime, lock, `min_covered`, single-scorer, flat base); `bench5` re-runs the pairs in kz's literal `[ice, gl]` order |
| `analysis/deepseek/p514_frozen.py` | real-list group structure (rank-1 group size, rank1==rank2 formula) |
| `analysis/deepseek/p514_fcells.py` | the decisive lines of all six fusion cells |
| `analysis/deepseek/p514_map.py`, `p514_c13.py`, `p514_knobs_diff.py`, `p514_neural.py`, `p514_npxnlc.py`, `p514_nlc.py`, `p514_count.py`, `p514_lines.py` | cell map, RR8 check, NPX/VT/NLC knob diff and per-notebook assignments, code-cell counts |
| `analysis/deepseek/p514_logs.py`, `p514_mix.py`, `p514_schema.py` | run-log extraction, bench score-set semantics, feature schema |
| `analysis/deepseek/p514/work/<notebook>/cNN.py` | every code cell of the six notebooks, extracted |
| `analysis/deepseek/work/p514_bench{2,3,4,5}.txt`, `p514_frozen.txt`, `p514_logs.txt`* | raw outputs |

\*`p514_logs.py` prints to stdout; rerun it to regenerate (no file is written).

---

## Reply summary (10 lines)

1. kz 0.514 = our 0.511 + one 16 k-char fusion cell (+ a disabled RR8 module, + one VT scorer the arms measured at +0.000).
2. That cell re-sorts same-formula groups inside ranks 1–25 by `z(1/(i+1)) + 0.5·z(ice) + 0.5·z(gl)`, slot-preserving, fail-closed.
3. With λ sum = 1.0 the models get exactly the prior's weight, so it only re-decides which isomer leads — measured value +0.003 (one molecule).
4. On our lists rank 1 and 2 share a formula in 94% of molecules, so it touches nearly everything; the knob that matters is λ.
5. Every other knob is measured dead: rank-1 lock −0.025, flat base −0.092, `min_covered` ±0.000, one scorer −0.022, deeper window no board value, GL policy already +0.008 for `[M+H]+`-only.
6. The three later notebooks add NLC and all lock rank 1, giving away the paid rank-2→1 swap (exp367/369 also raise NPX to .38; exp365 keeps .35 despite its title).
7. Bench (leak-free, proxy base): λ `.65/.65` +0.0130, `[.5,.85]` +0.0218, `[.5,1.0]` +0.0281, `[.5,1.25]` +0.0356 (+156 fixed/−25 broken); sizes are an upper bound.
8. Ranked tests on the same one line: `.65/.65`, `[.5,.85]`, `[.5,1.0]`, `[.5,1.25]`, then the control `[.35,.65]` — each `old` verified to occur exactly once.
9. Watch ICEBERG silently returning 0 molecules: in nine local runs it did, and the fusion degenerates to GLACIER-only (−0.022 by the bench).
10. Realistic upside is +0.003 to +0.008 (one or two rank moves at ~0.004 each), not the +0.018 needed for the 0.529 gold line.
