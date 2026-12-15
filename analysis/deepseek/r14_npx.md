NO-GO

# R14_NPX — the board's NPX/E180X gain is real but not reachable by any knob the leak-free benches can price

**Verdict in one line:** every arm fails its own random-jitter control; the 120-config NPX grid is
*flat* in the three knobs everyone would turn; tier C has **zero** candidates in every list in the
repo; and the queued `p531nx` probe (`NPX_LEAD_MAX 0.02 -> 0.10`) is a **no-op** because all 12 real
leaders already sit below 0.02. The only knob that changes anything is `NPX_ALT_DEPTH`, and that is an
untested exposure gamble, not an evidence-backed gain.

All work is under `analysis/deepseek/`; nothing in `kaggle/` or `HANDOFF.md` was touched.

---

## Defaults rejected

The three approaches most people would try first, and why they fail on *this* project:

### 1. "The NP benches show NPX fires once and gains +0.003 MRR -> GO."
Rejected. The benchmark truth is a table member by construction, so the gate is being judged by the
very membership it is supposed to detect.
- **Check a — truth coverage:** `in_table[truth]` = **100 %** on bench_npc (396 / 400 lists),
  **99.6 %** on v69fair (230) and **99.5 %** on web1208v69 (193).
- **Check b — classifier is blind inside an NP list:** truth median `p_np` = **0.99999** and
  non-truth median `p_np` = **0.99999** on v69fair and web1208v69. The classifier separates *natural vs
  synthetic*, not *true vs decoy*.
- **Check c — the gain is membership:** the promote-only arm (drop the leader-p gate) fires 204
  times with 77 fixes / 67 breaks, ΔMRR +0.027. Force the truth **out** of the table and the same
  arm fires 191 times with **0 fixes** / 67 breaks, ΔMRR **−0.188** [−0.216, −0.162]. The whole
  positive is the truth's table membership, i.e. the artifact the task warns about.

### 2. "Raise `NPX_LEAD_MAX` to catch more synthetic leaders." (this is the queued `p531nx`)
Rejected — the knob is inert on every list I can see.
- **Check a — the real leaders are already below 0.02:** the 12 real shipped candidate lists have
  `p0` = 2e-6 … **0.00648**; none is in [0.02, 0.10).
- **Check b — fires do not move:** 1/12 lists fire at `LEAD_MAX` = 0.02, 0.05, **0.10**, 0.20, 0.30,
  0.50. Expected fires on 400 are **33.3 at every value**.
- **Check c — the grid is flat:** under `drop_in_table=False`, all 60 configs on v69fair give the
  identical fires/fixes/breaks/ΔMRR, and so do all 60 on web1208v69 and all 60 on bench_npc; tims104
  gives 0 everywhere. `LEAD_MAX` never binds because the binding condition is the *alternative*, not
  the leader.

### 3. "Add an E180X tier C of drug-like, non-natural candidates."
Rejected — the tier cannot be populated from any candidate list in this repo.
- **Check a — the literal definition is empty:** `natural_products.parquet` has 153,964 unique
  `ik14`, of which `in_lotus` 151,885 and `in_npatlas` 33,497; rows in **neither = 0**. There are no
  "non-natural" rows in the knowledge table to promote.
- **Check b — the fallback never appears:** pool `src==1` ∩ not-natural ∩ not-A/B is 2,085 keys
  (2,025 after a drug-like + mass filter), but **0 of 8,328** bench candidates and **0 of 300** real
  candidates carry one of those keys.
- **Check c — pricing is identical:** A/B vs A/B/C give the same ΔMRR to 12 decimals on v69fair,
  web1208v69 and (for A/B) the real lists; there is no counterfactual to measure.

---

## Step 0 — the local rebuild is the deployed decoder, not a look-alike

Rebuilt exactly as decoded (`cell_23_dec0.py`): LightGBM (300 trees, lr 0.05, 63 leaves,
min_child_samples 40, subsample 0.8, colsample 0.5), 50,000 training rows = 25 k natural
(`natural_products.smiles`) vs 25 k synthetic (`enveda-180` minus naturals), Morgan r2 1024 count
bits + 19 RDKit descriptors.

| quantity | local rebuild | deployed `npx_audit.json` |
|---|---|---|
| train rows | 50,000 | 50,000 |
| holdout AUC | 0.9999 | 0.9999 |
| np-examples median p | 1.0 | 1.0 |
| np-examples share p>0.5 | 0.924 | 0.924 |
| `table_keys` | 483,105 | 483,105 |
| 12 real lists: changed / top1 / scored | **9 / 1 / 301** | **9 / 1 / 301** |

The replay of the 12 real lists reproduces the shipped audit exactly, so the prices below are the
deployed rule's, not a surrogate's.

---

## Step 1 — what `in_table` means exactly

For a candidate molecule `mol`:

```
key      = Chem.MolToInchiKey(mol)[:14]                      # raw, no tautomer canonicalisation
in_table = key in ( natural_products.ik14
                    ∪ enveda-np-examples.inchikey14
                    ∪ { pool_meta.key : pool_meta.src >= 2 } )
```

| component | source | keys |
|---|---|---|
| natural products | `analysis/deepseek/p524_kaggle_out/natural_product_knowledge_table/natural_products.parquet` `ik14` | 153,964 |
| deliberately-common NPs | `data/train.parquet` `ingest_lib == 'enveda-np-examples'`, `inchikey14` | 250 unique |
| pool consensus | `ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet`, `src >= 2` | 462,261 |
| **union (deployed)** | | **483,105** |

Two details that matter downstream:
- Using `natural_products.scorer_key` instead of raw `ik14` gives 465,445 keys; I tested both and
  they produce **identical** changed-list / top-1 counts on every list (the shipped
  `ideas4_b_npx_repro.json` says the same). The raw-`ik14` table is used below.
- `src` is a pool consensus count: `src>=2` is "seen by at least two sources". `src==1` (248,440 raw /
  2,085 non-natural non-A/B) is the only pool tier that could feed a tier C — and it never appears in
  a candidate list.

The classifier `p_np` is bimodal, not a soft score: over all 8,328 bench candidates the quantiles are
`[0, 0, 1e-5, 2.2e-4, 0.99955, 1, 1, 1, 1]` — about half the candidates are ~0 and half are ~1. It
is a natural-product *membership detector*; it does not rank decoys within an NP list.

---

## Step 2 — pricing the rank-1 NPX rule

### Benches (each reported separately)

| bench | lists | truth present | base MRR@25 | truth in_table | leader in_table | truth median p_np | non-truth median p_np |
|---|---|---|---|---|---|---|---|
| **bench_npc** `work/r1bench/bench_npc.json` + `r5bench/lists_npc.json` + `r5bench/scores_jnliang4_bench_npc.json` | 400 | 396 | 0.5717 | **100 %** | 86.3 % | ≈1 (all in_table) | — |
| **v69fair** `work/out_v69-fair{0,1,2}` | 234 | 230 | 0.6210 | **99.6 %** | 89.7 % | 0.99999 | 0.99999 |
| **web1208v69** `analysis/deepseek/work/web1208_v69_*` | 195 | 193 | 0.6151 | **99.5 %** | 88.7 % | 0.99999 | 0.99999 |
| **tims104** `r8_tims_scores_300.pkl` | 104 | 13 | 0.1162 | **0.0 %** | 0.0 % | 1.07e-5 | 2.79e-5 |

Notes the task asked for:
- `bench_npc` is priced on the **400 of 1,016** `lists_npc.json` queries that have a ≥2-candidate
  `top25` list and a jnliang4 score-dump entry (the other 616 have too few candidates); truth is
  found by InChIKey-14 match. It is the cleanest NP bench the repo has (real NP queries,
  10-candidate jnliang4 lists) and behaves like v69: truth in_table **100 %**, leader in_table
  **86.3 %**, base MRR@10 0.5717.
- The task text calls `web1208_v69_*` "234 NP lists"; the files contain **195 v69 / 209 np / 36 coco**
  queries. I used the 195 v69 lists and flag the mismatch.
- v69, web1208 and bench_npc are NP benches: **every truth is a pool member** and
  `enveda-np-examples` are "deliberately common" NPs. The rule therefore looks good there for a reason
  that does not exist on the hidden set.
- tims104 is the honest bench for the `not in_table` gate (truth `in_pool = 0`), but its candidate
  pool is synthetic-only: **0.2 %** of candidates are in-table, so the gate's "alternative in_table"
  condition is never satisfiable and the rule is structurally inert there. It is honest about the
  leader and blind to the rule.
- The 18 k timsTOF clean set is a score dump without a per-candidate truth+rank table in the same
  shape; I priced the four benches above plus the only real shipped candidate lists (next section)
  rather than force an incompatible join.

### The 120-config grid is flat under the deployed gate

`NPX_LEAD_MAX {0.02,0.05,0.10,0.20,0.30} × NPX_ALT_MIN {0.4,0.5,0.6,0.7} × NPX_ALT_DEPTH {3,5,10} ×
drop-not-in_table {no,yes}`.

| bench | deployed config (0.02 / 0.60 / 5 / keep gate) | best config | max-fire config |
|---|---|---|---|
| bench_npc | fires 1, fixes 0, breaks 0, **ΔMRR 0.00000** | (lead .20, altmin .40, depth 5, **drop gate**): 2 fires, 1 fix, 0 breaks, **ΔMRR +0.00188** [0, +0.00563] | (lead .30, depth 10, drop gate): 3 fires, 1 fix, 1 break, **ΔMRR +0.00063** |
| v69fair | fires 1, fixes 1, breaks 0, **ΔMRR +0.00285** [0, +0.00855] | identical (60/60 configs equal) | 7 fires, 1 fix, 6 breaks, **ΔMRR −0.00997** |
| web1208v69 | fires 1, fixes 1, breaks 0, **ΔMRR +0.00342** [0, +0.01026] | identical (60/60 configs equal) | 7 fires, 1 fix, 6 breaks, **ΔMRR −0.01197** |
| tims104 | 0 fires, **ΔMRR 0** | 0 fires, ΔMRR 0 | 0 fires, ΔMRR 0 |

Under `drop_in_table=False` (the deployed gate), **all 60 configs on a bench return the same
fires/fixes/breaks/ΔMRR on bench_npc, v69fair and web1208v69**: `LEAD_MAX`, `ALT_MIN` and
`ALT_DEPTH` do not bind on the NP benches at all. Raising or lowering any of them is a no-op there.
The only knob that changes anything is dropping the `not in_table[0]` condition, and that direction
buys at most one fix while adding breaks (v69fair 6 breaks per fix; bench_npc's best gate-dropped
config is 2 fires / 1 fix / 0 breaks = +0.0019, below its jitter max).

### Random-jitter control (same fire count, ≥100 draws)

| bench | observed ΔMRR | jitter mean | jitter p95 | jitter max | verdict |
|---|---|---|---|---|---|
| bench_npc (best, 2 fires) | +0.00188 | −0.00092 | +0.00126 | **+0.00292** | observed < jitter max, cannot reject chance |
| bench_npc (deployed, 1 fire) | 0.00000 | −0.00046 | 0.00000 | +0.00200 | observed < jitter max |
| v69fair | +0.00285 | −0.00051 | +0.00285 | +0.00285 | observed = **max**, cannot reject chance |
| web1208v69 | +0.00342 | −0.00030 | +0.00342 | +0.00342 | observed = **max**, cannot reject chance |
| tims104 | 0 | 0 | 0 | 0 | no-op |

The rule's entire positive is one fixed list. A random same-count swap over the same bench reaches
the same value. **No arm beats its control**, which by `SKILL_RULE.txt` is a fail.

### 50/50 split-half CI (200 seeds; fit-select on half A, evaluate half B)

| bench | mean | p05 | p50 | p95 | share > 0 | most-picked config |
|---|---|---|---|---|---|---|
| bench_npc | 0.00000 | 0 | 0 | 0 | **0.000** | (0.02, 0.4, 3, keep gate) |
| v69fair | +0.00276 | 0 | 0 | +0.00570 | **0.485** | (0.02, 0.4, 3, keep gate) |
| web1208v69 | +0.00340 | 0 | +0.00340 | +0.00680 | **0.500** | (0.02, 0.4, 3, keep gate) |

The sign of the gain on the held-out half is a coin flip (bench_npc: never positive at all). The
config selected on half A is almost always the deployed one — i.e. the grid has nothing to select.

### Decomposition: which half of the rule would "work"

Using the deployed config on v69fair, separating the two conditions:

| arm | fires | fixes | breaks | ΔMRR | reading |
|---|---|---|---|---|---|
| full (deployed) | 1 | 1 | 0 | +0.00285 | one list |
| demote-only (drop alt requirement) | 8 | 0 | **7** | **−0.01496** [−0.0256, −0.0043] | truth is the leader 7/8 times; demoting it is harm |
| promote-only (drop leader-p requirement) | 204 | 77 | 67 | +0.0274 [−0.0242, +0.0787] | coin flip |
| promote-only, truth forced **out** of table | 191 | **0** | 67 | **−0.1884** [−0.2155, −0.1620] | whole gain is membership |

The same on tims104 (the honest leader bench): demote-only fires 97, breaks 12,
**ΔMRR −0.0577** [−0.0913, −0.0288]; full and promote-only fire 0. So on the one bench where the
leader composition is honest, demoting a low-`p_np` leader is *actively harmful*, because the truth
is the leader in 12 of the 13 scoreable lists and `p_np` cannot tell the leader from the decoys.

### Full `npx_reorder` (rank-1 swap **plus** the ranks 2–25 tail re-sort)

| bench | full reorder ΔMRR | tail-only, deployed (λ .35, γ 1.5) | tail best over (λ, γ) | tail jitter mean / p95 / max |
|---|---|---|---|---|
| v69fair | +0.00297 | +0.00078 (3 up, 1 down) | +0.00114 (λ .15, γ 1.0–1.5) | −0.00480 / −0.00087 / +0.00114 |
| web1208v69 | +0.00354 | +0.00094 (3 up, 1 down) | +0.00137 (λ .15, γ 1.0–1.5) | −0.00532 / −0.00077 / +0.00170 |
| tims104 | 0 | 0 | 0 | 0 |

The full gain is almost entirely the single rank-1 fix; the tail contributes +0.0008 and does not
beat its jitter max.

### The only real shipped candidate lists (12 molecules of the 400-row p524 smoke run)

These are exposure counts, not accuracy (the smoke run overlaps training). They are the only lists
produced by the real candidate generator, so they are the only place the gate's knobs can be seen to
move.

- 300 candidates, **57 in table (19 %)**; tier A 87, tier B 11, **tier C 0**.
- All 12 leaders: **not in table**, `p0` = 2e-6 … 0.00648 (all < 0.02).
- Rank-1 fires: **1/12 at every `LEAD_MAX` from 0.02 to 0.50** -> 33.3 per 400. `ALT_MIN` inert.
- **`ALT_DEPTH` is the only live knob:** 5 -> **1/12 (33/400)**; 10 -> **3/12 (100/400)**;
  25 -> **7/12 (233/400)**.
- Full `npx_reorder`: **changed 9/12, top-1 moved 1/12** — reproduces the shipped audit exactly.
- E180X A/B: **changed 12/12, top-1 moved 11/12** (shipped audit: 12 changed, 10 top-1).

So the +0.005 the board gives NPX is a *tail re-sort on ~75 % of lists plus one rank-1 flip*, not a
rank-1 classifier triumph. And the probe already queued for tomorrow changes none of it.

---

## Step 3 — E180X tier C: definition and price

**Literal definition** (from the task): knowledge-table rows that are non-natural, drug-like, and not
already tier A/B.

- `natural_products.parquet`: 153,964 unique `ik14`; `in_lotus` 151,885, `in_npatlas` 33,497,
  **neither = 0**. There is no "non-natural" row in the table, so the literal tier C is the empty set.
- **Fallback definition** (the only one that can be built): pool `src == 1` (single-source, i.e. not
  in the `src>=2` natural consensus), not in tier A, not in tier B, and drug-like —
  MW 180–600, logP −1.5…5.0, HBD ≤ 6, HBA ≤ 12, rotatable ≤ 12, rings 1–12, fCSP3 ≥ 0.15.
  Pool residual: 2,085; after the drug-like + mass filter: **2,025 keys**.

**Price:** 0 candidates on every measurable surface.

| surface | candidates | in tier C0 |
|---|---|---|
| v69fair | 5,733 | 0 |
| web1208v69 | 4,810 | 0 |
| 12 real lists | 300 | **0** |
| all bench candidates (unique) | 8,328 | 0 |

Consequence: `price(A/B)` and `price(A/B/C)` are **identical to 12 decimals** on every bench
(v69fair A/B ΔMRR +0.00150; web +0.00179; the 12 real lists change 12/12 with top-1 moved 11/12
either way). E180X is a *reorder-only* stage; it never sees a tier-C candidate, so a tier C cannot
change a single list without also changing candidate generation — a different stage that no bench
here can price.

Also worth recording: on v69fair the truths are **tier A 0 / tier B 1**, and on web1208v69 the same.
The NP benches cannot price the existing E180X A/B either — the truths are natural products, not
synthetic-library members. E180X can only be judged by exposure (12/12 changed, 11/12 top-1) and by
the board, which already says +0.005.

**Tier C verdict: NO-GO** — unreachable in the reorder, unpriceable offline, and its literal
definition does not exist in the data.

---

## Step 4 — probe changes (≤2, ranked)

Given the control result, **no probe is evidence-backed**. The honest first action is to *cancel or
repurpose the queued `p531nx`*: `NPX_LEAD_MAX 0.02 -> 0.10` changes **0 lists** on all 12 real lists
and on all four benches (expected fires 33.3/400 before and after, identical set). If the slot must
be spent on this family, the only knob that moves the real generator is `NPX_ALT_DEPTH`:

**Probe 1 (rank 1) — conservative depth increase**
- cell: `analysis/outside/p531s_decoded/cell_02.py`, line 124
- old text: `NPX_ALT_DEPTH = 5`
- new text: `NPX_ALT_DEPTH = 10`
- expected fires on 400: **100** (from 33), i.e. 3/12 real lists instead of 1/12.
- why this one: it is the only knob of the four that changes the fire set on the real generator; it
  keeps the promoted alternative inside the top 10, so the rank-1 jump stays bounded. It is a
  lottery ticket: the offline sign is unmeasurable and the control rejects the current arm.

**Probe 2 (rank 2) — aggressive depth increase**
- cell: `analysis/outside/p531s_decoded/cell_02.py`, line 124
- old text: `NPX_ALT_DEPTH = 5`
- new text: `NPX_ALT_DEPTH = 25`
- expected fires on 400: **233** (from 33), i.e. 7/12 real lists.
- why: maximum exposure of the same rule; only use it if Probe 1 comes back non-negative, because
  the extra lists are ones whose first in-table alternative is at rank 11–25 and promoting those to
  rank 1 is the least supported move in the family.

Do **not** spend a slot on: `NPX_LEAD_MAX` (inert), `NPX_ALT_MIN` (inert), dropping the
`not in_table[0]` gate (negative: 6 breaks per fix on v69, −0.058 on tims), or a tier C (0
candidates).

---

## Bottom line

- Board truth: NPX and E180X are each worth ~+0.005. My rebuild reproduces the deployed NPX stage
  exactly (9 changed / 1 top-1 / 301 scored on the 12 real lists), so this is not a reconstruction
  artefact.
- But that +0.005 is the **tail re-sort** (9/12 lists changed, 1 top-1) plus one rank-1 flip — the
  rank-1 rule itself fires once per bench and ties its random-jitter max, and its split-half sign is
  a coin flip. There is no leak-free evidence that the rank-1 classifier is doing anything. On
  bench_npc, the cleanest NP bench, the deployed config fires once and moves **nothing** (ΔMRR 0).
- The three knobs the task proposes to sweep (`LEAD_MAX`, `ALT_MIN`, `ALT_DEPTH`) are **flat** under
  the deployed gate on all three NP benches; only `ALT_DEPTH` moves the real generator.
- Tier C is the empty set in the knowledge table and 0/300 in the real lists; A/B vs A/B/C is
  identical everywhere. **NO-GO.**
- The queued `p531nx` probe is a **no-op**; replace it with `NPX_ALT_DEPTH 5 -> 10` if a slot must
  be spent, and treat the result as an exposure test, not a validated gain.

Artifacts: `work/r14n_npx_cache.parquet` (8,328 candidates with `p_np`/`in_table`),
`work/r14n_npx_grid.csv` (360 rows), `work/r14n_npx_price.json`, `work/r14n_bench_npc.json`,
`work/r14n_npx_decomp.json`, `work/r14n_tail.json`, `work/r14n_e180x.json`,
`work/r14n_real12.json`, `work/r14n_real12_sweep.csv`, `work/r14n_knobs_real12.json`.
