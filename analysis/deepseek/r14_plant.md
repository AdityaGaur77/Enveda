NO-GO

# R14_PLANT — a third rank-1 rule for the NPX/E180X family

**Verdict: NO-GO.** The rule is sane, its per-fire read is the cleanest in the family (2 fires,
2 rescues, 0 breaks on the branch-family bench, permutation p = 0.011), but it fires 4.1 per 400
on that bench (below the task's 5-of-400 floor; its opportunity ceiling there is 6.2), it fails
the project gate (held-out CI lower 0.000 vs jitter p95 +0.342/+1.111 on v69, +0.622/+0.518 on
np209), and on the leak-free bench its gain equals the random-jitter mean at the same fire count.
The cell ships **disabled** (`ENABLE_R14PLANT` default False) so the probe can arm it with one
flag.

---

## 0. Defaults rejected

Three things most people would try first, and why not here (each checked: could it fit another
project / is it the first thing anyone would try / one sentence why it fits HERE).

1. **"In COCONUT ⇒ plant NP" membership as the rank-1 test.** Reject: the large majority of
   COCONUT is plant-derived, so this is a prior, not a discriminator — and it is exactly the
   ISDB-LOTUS membership rule that was already NO-GO offline. It cannot separate a plant NP from
   a plant NP; it only says "this key exists". Fits no project's list-ranking problem.
2. **NPClassifier pathway/superclass (or any learned class score) as a soft re-ranker.** Reject:
   the bench truths are 70.8% plant, so any classifier trained/scored on them learns "plant is
   more likely" and would promote a plant candidate on nearly every list — fires ≫ 40 of 400,
   which is disqualified before it is even priced. It also drags a model artifact into the
   dataset, when the whole family's point is a 1.6 MB key table.
3. **Global re-weighting: constant bonus for plant provenance over all 25 ranks** (or blanket
   demotion of every non-plant NP). Reject: same fire-count blowout, and it is the
   popularity-prior shape that already lost −0.064 on this board. It is also unjudgeable
   offline for the reason in §5.

What is left, and what fits *here*: a **surgical rank-1 swap**, only when the rank-1 leader's
provenance claim is thin (one non-plant organism record) and a plant NP is already sitting at
ranks 2–5. That fires on a few percent of lists, changes at most two slots, and its failure mode
is bounded to one rank-1 position.

---

## 1. The frozen rule (variant A4)

```
R14PLANT(candidate list, ranks 1..N):
  let L = rank 1
  fire iff  L is in the NP knowledge table
            AND kingdoms present, NO Archaeplastida, >=1 of {Fungi, Metazoa, Bacteria}   (non-plant-only)
            AND n_organisms(L) <= 1                                                       (weak claim)
            AND some candidate at ranks 2..5 is Archaeplastida-positive                  (plant-provenance NP)
  action:  plain swap of rank 1 with the FIRST such plant candidate in ranks 2..5.
           Only those two members change slots; the multiset is invariant.
```

The `n_organisms <= 1` guard is not decoration. Removing it, the same rule fires 3× on v69 and
the extra fire **breaks** the truth (`RYMZZMVNJRMUDD`, leader n_org = 2); on the panel it turns
the two 0-fire scenarios into 3 fires with 1 break each, and the third scenario from 3 fires /
1 break into 4 fires / 2 breaks (§5). With the guard, v69 is 2 fires / 0 breaks and both
reference-based panel scenarios go to **0 fires**.

Reason it is plausible: the hidden set is 400 timsTOF spectra from Enveda plant-extract work.
A leader whose only recorded source is a single fungal/bacterial/marine organism record is a thin
claim for a plant extract; a plant-provenance NP at rank 2–5 is the stronger claim and should be
rank 1.

---

## 2. Fire counts (step 1 of the task)

`work/r14p_opp.json` — opportunity = rank-1 non-plant-only **and** a plant NP at ranks 2–5,
regardless of the leader's n_org; A4 fires = the opportunity rows whose leader also has
`n_organisms <= 1`. (The "weak non-plant leader" column is the leader-side count alone.)

| bench | lists | weak non-plant leader | opportunity | per 400 | A4 fires | per 400 |
|---|---|---|---|---|---|---|
| v69 (branch-family export) | 195 | 6 | 3 | 6.2 | **2** | **4.1** |
| np209 (leak-free timsTOF NP, enveda-np-examples) | 209 | 16 | 11 | 21.1 | **10** | **19.1** |
| coco36 | 36 | 2 | 1 | 11.1 | 1 | 11.1 |
| panel / reference_in_other_libraries | 250 | 5 | 3 | 4.8 | 0 | 0.0 |
| panel / structure_in_pool_no_reference | 250 | 3 | 3 | 4.8 | 0 | 0.0 |
| panel / structure_removed_from_pool | 250 | 11 | 4 | 6.4 | 3 | 4.8 |

Read the first two rows together with the hidden-set shape. **The fire rate is capped by the
lists, not by the rule**: on the v69 shape even a perfect rule can fire at most 3 times
(6.2/400), so it cannot reach the 5-of-400 floor there; on the np209 shape the ceiling is 21.1
and the rule fires 19.1, comfortably inside 5–40. Which shape the 400 hidden spectra have is
unknown, and that is the single biggest reason this is not a GO.

---

## 3. Price (step 3, first half) — `work/r14p_final.json`

MRR@25, plain swap, tie-averaged. Panel scenarios use their own truth column (the 3×250 panel
scenarios have different base MRRs: 0.9548 / 0.9706 / 0.3605).

| bench | n | fires | rescues | breaks | base | new | Δ |
|---|---|---|---|---|---|---|---|
| v69 | 195 | 2 | 2 | 0 | 0.6151 | 0.6203 | **+0.513pp** |
| np209 | 209 | 10 | 1 | 0 | 0.2256 | 0.2280 | **+0.239pp** |
| coco36 | 36 | 1 | 0 | 0 | 0.4840 | 0.4840 | +0.000pp |
| panel / reference_in_other_libraries | 250 | 0 | 0 | 0 | 0.9548 | 0.9548 | +0.000pp |
| panel / structure_in_pool_no_reference | 250 | 0 | 0 | 0 | 0.9706 | 0.9706 | +0.000pp |
| panel / structure_removed_from_pool | 250 | 3 | 0 | 1 | 0.3605 | 0.3573 | −0.320pp |

**No bench loss** except the panel scenario that cannot judge this rule (§5). Fire anatomy:

- v69: both fires are alt@rank 2 and both are **rescues** — `ACNHBCIZLNNLRS` rescued from
  `PWXAIDADKSQDLI` (n_org 1), `JYGXADMDTFJGBT` from `HFSXHZZDNDGLQN` (n_org 1).
- np209: 10 fires, 1 rescue (`BJRNKVDFDLYUGJ` from `XNWSHCWMPQATIY`), 0 breaks; the other 9
  fire on lists where the truth sits elsewhere in the top 25, so they are rank-shuffles that
  cancel in MRR. Two sit at rank 3, one at rank 5 — the rule does use ranks 3–5, not just 2.
- coco36: 1 fire at rank 5, no-op in MRR.
- panel removed: 3 fires, 1 break (`QQTZGKRXYRFKIF`, where leader == truth, a non-plant truth).

Route check: with the same guard but a rotate-to-2 action instead of a plain swap, v69 and np209
deltas are identical; only the panel-removed scenario differs (−0.200pp vs −0.320pp). So the
"swap vs rotate" choice does not carry the result — the guard does.

---

## 4. Gate: controls and held-out split

The project gate (from `r13_fx.md`): the held-out 50/50 CI **lower** bound must clear the
random-jitter **p95**. Jitter-B is the SKILL-shape control (λ grid, 200 draws, λ fit-selected);
Jitter-A is the matched-fire-count control (400 draws); both are reported for every bench the rule
fires on.

### 4a. 200-seed 50/50, fit half selects among {A4, A4 with alt ≤ 3, unguarded}, test half scored

| bench | mean | CI5–95 | P(>0) | mean test fires | picks |
|---|---|---|---|---|---|
| v69 | +0.558pp | **[0.000, +1.087]** | 0.81 | 1.09 | A4 200/200 |
| np209 | +0.249pp | **[0.000, +0.515]** | 0.53 | 4.93 | A4 200/200 |

Both CI lowers are exactly 0.000: on a majority of half-splits the test half contains no fire at
all, so the gain is zero, not positive. The fit half never prefers the restricted or the
unguarded variant — useful (the guard is stable, not overfit) but not evidence of edge.

### 4b. Jitter-A — same fire count, random lists, random rank 2–5 target, 400 draws

| bench | arm | mean | p95 | max | P(jit ≥ arm) |
|---|---|---|---|---|---|
| v69 | +0.513pp | −0.212pp | +0.342pp | +0.726pp | **0.005** |
| np209 | +0.239pp | −0.022pp | +0.622pp | +1.196pp | 0.292 |
| coco36 | 0.000pp | +0.030pp | +1.389pp | +2.222pp | 0.863 |

v69 beats this control (its two fires are both rescues — very unlikely by chance, p = 0.005).
np209 does not (the control's p95 +0.622 > the arm's +0.239).

### 4c. Jitter-B (SKILL shape) — per-member score jitter over the top-25, rule re-run, λ fit on the same grid so the jittered lists reproduce the arm's fire count, 200 draws

| bench | arm | λ (jitter fires) | mean | p95 | max | P(jit ≥ arm) |
|---|---|---|---|---|---|---|
| v69 | +0.513pp | 0.25 (2.1) | +0.317pp | **+1.111pp** | +1.692pp | 0.32 |
| np209 | +0.239pp | 0.25 (10.0) | **+0.237pp** | **+0.518pp** | +0.718pp | 0.60 |

This is the decisive row. On **np209 the arm's +0.239pp is exactly the jitter's mean +0.237pp**
— the gain is the rank-convexity floor of MRR@25, not an edge. And on both benches the jitter p95
(+1.111 / +0.518) dwarfs the arm.

**Gate result:** v69 CI lower 0.000 vs Jitter-B p95 +1.111 (Jitter-A +0.342) → fail. np209 CI
lower 0.000 vs +0.518 (+0.622) → fail. So: NO-GO, unambiguously.

### 4d. Permutation — is the *chosen* fire set better than a random set of the same size?

Random lists, random rank 2–5 target, 4000 draws, count rescues:

| bench | observed | p |
|---|---|---|
| v69 | 2/2 rescues | **0.011** |
| np209 | 1/10 rescues | **0.517** |

The v69 signal is real *on those two lists* — but two lists is not a rule, and v69 is the
branch-family export, not the hidden-set shape. On the leak-free 209-query bench the rescue rate
is pure chance.

---

## 5. Where the benches cannot judge this rule

This is the honest limit, and it is the same one the task warns about for membership rules.

- **`enveda-np-examples` truth composition** (`work/r14p_npex_comp.json`, 250 unique truths):
  **177 plant (70.8%) / 51 absent from both sets (20.4%) / 22 non-plant (8.8%)**. Only **4** of
  the 250 are *weak* non-plant truths (n_org ≤ 1): `GRBXNADBNJGZRK`, `MKUXAQIIEYXACX`,
  `QQTZGKRXYRFKIF`, `TWDKBDSVUUKABK`. So this bench can only be broken by a fire colliding with
  one of 4 molecules, and in fact nothing breaks — the bench is structurally blind to the
  downside, and its 70.8%-plant composition means a plant-promoting rule is flattered by
  construction. (This is the same artifact that made the LOTUS scorer look good offline.)
- **Panel `structure_removed_from_pool` cannot judge it either**: 151 of its 250 rows have no
  truth in the pool, and its only reachable truths are non-plant, so every fire is either a
  no-op or a break. Its −0.320pp is a property of that scenario, not evidence against the rule.
- **Panel `reference_in_other_libraries` / `structure_in_pool_no_reference`** are the two
  judgeable scenarios; A4 fires **0** there. The unguarded variant fires 3 and breaks 1
  (−0.20 to −0.32pp, depending on where the demoted leader lands). That is the entire value of
  the `n_org ≤ 1` guard, and it is the strongest positive fact in this report — but "does not
  fire" is not "does good".
- The **hidden set** is the only place the downside can be measured: if ~8.8% of hidden truths
  are non-plant (the panel's 22/250 share), a fire has ~1-in-11 chance of breaking. Four to
  twenty fires per 400 means the expected cost is small — which is why the cell is worth
  *probing*, and why the offline evidence is not enough to arm it blind.

---

## 6. Verdict against the task's GO test

GO required: (i) sane fire count 5–40 of 400, (ii) a clear reason, (iii) no bench loss.

| criterion | result |
|---|---|
| fire count 5–40 / 400 | **partial at best** — 19.1/400 on the np209 shape, but **4.1/400 on the v69 shape**, below the floor, and the v69 shape's *opportunity ceiling* is 6.2/400 |
| clear reason | **yes** — thin non-plant provenance on a plant-extract library, surgical two-slot swap |
| no bench loss | **yes except the unjudgeable scenario** — +0.513 / +0.239 / +0.000, 0 breaks, panel ref+pool 0 fires |
| held-out CI lower > jitter p95 (project gate) | **no** — 0.000 vs +1.111 / +0.518 |
| arm > jitter mean (SKILL control) | **no on np209** — +0.239 vs +0.237 |

Two of three GO criteria are met and the gate is failed. **NO-GO**, with the cell kept as a
one-flag probe.

---

## 7. What would flip it

1. **A bench with 30–60 fires on a plant-extract-shaped list set** (the hidden set is 400; v69 is
   195 and fires 2, np209 is 209 and fires 10). With ~40 fires the permutation test gains power
   and the CI lower bound can move off 0.000.
2. **A single armed probe.** Set `ENABLE_R14PLANT = True` in p531s, run, then read
   `r14plant_audit.json`: `fires`, `top1_changed`, and the public-LB delta. Expected size if the
   fires transfer: each existing arm is worth ≈ +0.005; this one is a 2-fire arm on the v69 shape
   and a 10-fire arm on the np209 shape, so ≈ +0.005 at best and 0.000 at worst — the probe is
   cheap and it is the only measurement that matters.
3. **A weaker guard that keeps the panel safety but raises the fire count** — e.g. `n_org ≤ 2`
   with a requirement that the non-plant kingdoms be *exactly one* of Fungi/Metazoa/Bacteria.
   Not priced here; it is the obvious next knob and it should be tried before the rule is dropped
   entirely.

---

## 8. The cell and its data (step 2)

- Cell: `analysis/deepseek/r14_plant_cell.py` — self-contained (csv/io/json/os/time/uuid/pathlib +
  pyarrow + rdkit), mirrors cell 25's shape (`_PL_*` globals, `pl_load_keys`, `pl_keyer`,
  `pl_swap`, `pl_run`, `_pl_selftest`, notebook branch + `__main__` dry run), atomic
  `os.replace`, multiset + concurrency byte guards, pre-image
  `work/submission_pre_r14plant.csv`, audit `work/r14plant_audit.json`, fail-closed on every
  error. `python analysis/deepseek/r14_plant_cell.py` prints `self-test passed` and its commit-mode
  dry run loads `r14_plant_keys.parquet` (170,457 rows) and reports status `applied`, 1.4 s.
- `analysis/deepseek/r14p_cellcheck.py` runs the end-to-end path: fires M1/M2
  (`ACNHBCIZLNNLRS` ↔ `PWXAIDADKSQDLI`, `JYGXADMDTFJGBT` ↔ `HFSXHZZDNDGLQN`), leaves M3 (plant
  leader already) / M4 (no plant in the top-5) / M5 (leader not in the table) byte-identical,
  multiset preserved on all five, pre-image written, and the no-fire and disabled paths leave
  the file unchanged. It **passes**.
- **Data file**: upload `analysis/deepseek/work/r14_plant_keys.parquet` as a Kaggle dataset —
  **1.63 MB, 170,457 rows, columns `k`/`plant`/`nonplant`/`norg`** (106,721 plant,
  40,231 non-plant keys; both `ik14` and `scorer_key` namespaces unioned). Far below 500 MB. The
  loader also accepts the full `natural_products.parquet` (9.58 MB, `kingdoms` + `n_organisms`)
  if it is already attached, so no new dataset is strictly required — but the compact file is
  the recommended one. Place it anywhere under the input dir; the loader globs by name.
- **Exact p531s insertion**: a new cell **immediately after cell 25 (E180X demotion) and before
  original cell 26 (the E180X report cell)** — i.e. paste directly below the final
  `if globals().get('_EX_NOTEBOOK_RUN', True) and 'ROOT' in globals():` / `ex_run(...)` block of
  cell 25, and well before the overlay/e160 fusion cells (original cell 36/37) touch
  `submission.csv`. Content = the whole of `r14_plant_cell.py`, verbatim (its first line is the
  marker comment `# ── Stage 8e: R14-PLANT — demote a rank-1 leader whose only LOTUS provenance is
  non-plant ─────────`). With the default `ENABLE_R14PLANT` unset it writes `r14plant_audit.json`
  with `status: disabled` and does not touch `submission.csv`, so inserting it is free.

---

## 9. Reproduce

```
python analysis/deepseek/r14p_keys.py       # builds work/r14_plant_keys.parquet + price
python analysis/deepseek/r14p_opp.py        # fire counts / opportunity ceilings
python analysis/deepseek/r14p_final.py      # price, 50/50 CI, Jitter-A/B, permutation -> r14p_final.json
python analysis/deepseek/r14p_comp.py       # truth composition of enveda-np-examples
python analysis/deepseek/r14_plant_cell.py  # cell self-test + dry run
python analysis/deepseek/r14p_cellcheck.py  # end-to-end cell test
```

Numbers quoted above come from `work/r14p_final.json` (price, split, controls, perm, fire
anatomy), `work/r14p_opp.json` (fire ceilings), `work/r14p_npex_comp.json` (composition) and
`work/r14p_report_tab.json` (guard ladder).
