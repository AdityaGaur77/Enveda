# AN_GEN — candidates generated from the 5 spectral anchors, ranked by the analogue vote

**Verdict: NO-GO.** The mechanism is real but redundant with the shipped vote everywhere it can be
measured, and every insertion form that could monetise it is zero-to-negative. Reach exists (13/100
warm truths are a one-step derivative of the 5 anchors, median product-rank 3), but **12 of the 13
generated truths are already surfaced by the shipped analogue vote** — the vote and the generator
consume the same evidence (the anchor neighbourhood), so the generator adds no query the vote did not
already have. The one residual is ranked 48th of ~100 products by the vote score and no arm reaches
it. Because products are one edit from an anchor, they systematically outscore PubChem tier rows
under the vote formula, so letting them compete for the 5 slots **destroys** the vote's own wins
(merged5 −0.066 mrr5 warm, 95 % CI [−0.086, −0.048]; gen5 −0.083; both p(Δ≤0)=1.000), and giving
them only spare slots is exactly zero on mrr5 and −0.0009 MRR@25 [−0.0022, 0.0000]. The oracle bound
closes the case: **a perfect product ranker, generation held fixed, is worth +0.0022 headline warm,
+0.0004 cold, +0.000 colder** — an order of magnitude under the +0.015 bar. Leak-free reach collapses
13 → 4 → 0 across warm → cold → colder. No patched notebook is shipped (nothing to patch).

## Defaults rejected

The three approaches most people would try first, and the project facts that moved each:

| # | default | rejected because | what was done instead |
|---|---|---|---|
| 1 | Apply the fixed one-step reaction table (`vt_core` / `casmi/derive.py`, 46 transforms) to each anchor and keep products in the mass window | The anchors are **not** near the query mass: their precursor deltas on this bench run 0–210+ Da, and the fixed table's shifts (±H₂, +O, +CH₂, +glycosyl …) only reach the window when the anchor is already within one small shift of it. `analysis/graft` built the mass-conditioned substituent swap precisely because fixed tables cannot hit an arbitrary mass from an arbitrary parent | `graft.graft(anchor, delta=target−mass(anchor), sublib, tol=10 ppm)` + `graft_iso` when the anchor already sits in the window — the closed line's own machinery, so the only changed variable is the parent source |
| 2 | Rank the generated products by the graft library count (`log10 n`, the closed graft line's scorer) | That scorer is what shipped at LB 0.478/0.482 (negative; `budget.md` §5); the only ranking signal with measured positive evidence in this line is the analogue vote (`analog.md` +0.0775), and the task prescribes "rank them by the analog score" | Products scored exactly like tier rows: `max_j modcos_j⁴ · Tanimoto(product, anchor_j)` over the top-5 anchors — the same formula, the same fingerprints (Morgan r2 2048, stereo-stripped), directly comparable to the vote |
| 3 | Build the bench on the population the premise names (isobench truths missing from the PubChem tier, `work/class3/misses.csv` popNaN-88) with a fresh retrieval | Those queries carry no adduct/precursor metadata, so the deployed modified-cosine retrieval would run on an assumed ionisation mode per source — an unmeasured assumption that would drive every anchor; and the an_\* line's frozen bench already has leak-checked warm/cold/colder anchors and reference numbers to reproduce | Primary bench = `big_depth` 100 (the instrument of `an_var`/`an_cold`/`an_full`/`an_ret`), warm+cold+colder; the premise population is explicitly declared **unmeasured** (§6) rather than approximated with a muddy proxy |

Per-choice checks (could-it-fit-another-project / is-it-the-obvious-pick / why-here): insert-only arms
at positions 2,4,6,8,10 — `an_pool` measured that re-ordering a good list hurts, `an_full` priced
insertion as the safe form; identity-level dedup for products (the competition's
`metric_identity`, not raw InChIKey-14) — products are new structures, so the thing that must not be
double-inserted is the metric's identity, which is also the task's leak rule; the ±10 ppm window and
the top-5 anchor cap — the shipped cell's own window and `_NNET_LIB_K = 5`.

---

## 1. Instrument and validity

| item | value |
|---|---|
| bench | `big_depth`: the 100 held-out sanpier-validation timsTOF class-3 truths (all 100 are PubChem-tier rows — the bench was built on tier windows) |
| anchors | deployed retrieval parquets, truth excluded by raw InChIKey-14 **and** canonical tautomer re-key: warm `analog_var_neighbors_2ad.parquet` (89/100 queries, ≤8 kept, top-5 used), cold `an_cold_enveda_neighbors.parquet` (68/100, train without every `enveda-180` row), colder `an_cold2_neighbors.parquet` (50/100, also without `pluskal_ms2`) |
| generation | per anchor: `delta = truth_mass − ExactMolWt(anchor)`; `graft.graft(anchor, delta, sublib(cmin=3), tol=10 ppm·mass, top_per_site=6, max_products=300)`; `graft_iso` added when \|delta\| ≤ tol; products re-filtered to ±10 ppm of the truth mass on `ExactMolWt` |
| product yield | p50 70 products/query warm (max 262), p50 50 cold, p50 38 colder; generation fires on exactly the anchor-covered queries (89/68/49) |
| score | the deployed vote on the top-5 anchors: `max_j modcos_j⁴ · Tanimoto` |
| arms | insert-5 at output positions (2,4,6,8,10) over the base top-25 by the frozen sanpier model — the `an_full` harness; `ext5` = shipped tier picks keep 2–10, products fill 12,14,16,18,20 |
| metric | `mrr5 = 1/(2r)` for output rank r ≤ 5, `gain = 0.4·796/897·mrr5`; paired bootstrap 4,000 draws |
| validity check | `shipped_cos4` reproduces `an_full.md` §4 to the last digit: **0.10667 mrr5 / +0.03786 gain / 0.22832 MRR@25 warm**, 0.03792/+0.01346 cold |
| truth matching | a product counts as the truth iff its competition metric identity (`formulainj/_frozen/cells/f47.py`: stereo-stripped tautomer-canonical InChIKey-14 + heavy-atom composition) equals the truth's; list duplicates resolved to the **first** occurrence (the metric's own `safe_extend` rule). Two bench bugs found and fixed before any verdict was read: product entries were compared against the raw bench key (never matchable), and double matches kept the deeper rank |

## 2. Reach and rank (the task's primary ask)

| scenario | queries with products | **truth generated** | truth rank among products (of generated) |
|---|---|---|---|
| warm | 89/100 | **13/100** (14.6 % of anchored) | p50 3 · top-1 5 · top-5 8 (n = 13) |
| cold | 68/100 | **4/100** | p50 10.5 · top-5 2 (n = 4) |
| colder | 49/100 | **0/100** | — |

The warm hits are one-step edits of the **top** anchor (anchor prank 1 in 10/13; modcos 0.62–0.98;
Tanimoto(anchor, truth) 0.32–0.79) and the edits are the closed graft/derive families:
`*C>>H` (demethylation), `*Br>>*Cl`, `H>>*C` (methylation), `*C>>*c1ccccc1`, `*CN>>*N`,
phenyl↔cyclohexyl, an o-/p-F phenyl reposition. Cold survival: **3 of the 13** warm hits survive
removing every `enveda-180` row; the fourth cold hit is cold-only; **0 survive colder**.

## 3. Insertion arms (100 tasks, paired vs shipped)

| arm | warm mrr5 (Δ [95 %]) | cold mrr5 (Δ [95 %]) | colder mrr5 (Δ [95 %]) |
|---|---|---|---|
| `shipped_cos4` (reference) | 0.10667 | 0.03792 | 0.01250 |
| `ext5` products in spare slots 12–20 | 0.10667 (**+0.0000** [+0.0000,+0.0000]; MRR@25 −0.0009 [−0.0022,+0.0000]) | 0.03792 (+0.0000; MRR@25 −0.0009) | 0.01250 (+0.0000; −0.0005) |
| `merged5` tier ∪ products, one vote | 0.04042 (**−0.0663** [−0.0863,−0.0475], p≤0 1.000) | 0.01667 (−0.0213 [−0.0338,−0.0100]) | 0.00250 (−0.0100 [−0.0200,−0.0025]) |
| `gen5` products only | 0.02417 (**−0.0825** [−0.1038,−0.0613], p≤0 1.000) | 0.00917 (−0.0288 [−0.0450,−0.0150]) | 0.00000 (−0.0125 [−0.0250,−0.0025]) |

Why the competing arms lose: a product is one edit from an anchor, so its Tanimoto to that anchor is
high by construction; under `max_j modcos⁴·Tanimoto` products systematically outscore PubChem tier
rows and **displace the vote's correct picks** — the truth lands in the top-5 inserts for 47/100
queries under the shipped vote and 16/100 under merged5 (warm). `ext5` cannot lose the vote's wins
and still gains nothing: it has no truth to insert that the vote did not already insert (§4), and the
5 extra products push 5 base rows off the 25 (−0.0009 MRR@25, CI touching zero).

## 4. Redundancy: generation rediscovers the vote's own wins

| warm population | n | what the arms do there |
|---|---|---|
| generated truths already shipped-won (output rank ≤ 10) | **12** | ext5/gen5/merged5 either re-insert the truth where the vote put it (same mrr5) or, by replacing the tier picks with products, drop it (merged5 top5 0.47 → 0.16) |
| generated truth the shipped vote missed | **1** (`LMADZSLELOKMDI`) | the vote scores the truth **48th of ~100 products**; no arm inserts it (its tier row is also outside the base 25) |
| shipped-won truths not generated | 47 | untouched by ext5; harmed by merged5/gen5 |
| no anchors (no products, no vote) | 11 | both mechanisms empty — generation has no parents exactly when the vote has no anchors |

The 12/13 overlap is not a coincidence: the vote ranks the truth's **tier row** high because the same
anchors vote for it; the generator rebuilds the truth from those anchors. Same evidence, slower route.

## 5. Oracle ceiling

`an_gen_oracle.py`: if the truth-product were always ranked **first** among products when generated
(a perfect ranker over the generated set) and the shipped picks kept otherwise, the truth enters at
output rank 2: warm mrr5 0.11292 vs 0.10667 → **+0.00625 mrr5 = +0.0022 headline**; cold +0.0004;
colder +0.000. With the measured (median-rank-3) score the realisable number is ≤ 0 (§3). Even the
ceiling is 7× under the +0.015 bar, so no future scorer over this generated set can rescue the arm
**on this bench**.

## 6. What is and is not measured

- **Established (leak-free):** on the line's frozen class-3 bench, anchor-anchored one-step generation
  reaches 13 % of truths warm but 12/13 of those redundantly; every insertion form is zero-to-strongly-
  negative; the perfect-ranker ceiling is +0.0022 headline; reach collapses to 4 % (cold) and 0 %
  (colder) when the query's own source is removed. Anchors: **0 metric-identity violations** in all
  three parquets (659/226/149 anchor rows audited against the f47 competition identity).
- **Not measured — the premise population.** The task's target is truths *not* in the PubChem tier,
  where the vote has nothing to rank. This bench contains none by construction (all 100 truths are
  tier rows). The closest on-disk proxy (popNaN-88, `work/class3/misses.csv`) has no adduct-resolved
  spectra, so the deployed retrieval cannot run on it without an assumed ionisation mode per source;
  that build did not fit the budget and is the one open cell. What the measurable slices say against
  it: generation fires only where anchors exist, and anchor existence is what the vote already burns —
  a not-in-tier truth would need the same strong anchor neighbourhood for generation to hit it, and
  §5 bounds the value of hitting it at ~+0.002 headline even with a perfect ranker at warm-strength
  anchor density.
- The 5-slot mrr proxy and its assumptions are inherited from `analog.md`/`an_full.md` unchanged.

## 7. Cost (not the blocker)

Generation: **0.14 s/task** warm (p90 0.24), + fingerprinting ~150 products ≈ 0.2 s — ~0.3–0.5 s per
query against the deployed analogue cell's 982 s. Bench wall: 167–373 s per scenario at 12 workers.
A patched cell would have been affordable; there is nothing worth patching.

## 8. Reproduce

```
py -3.14 -X utf8 analysis/deepseek/an_gen_peek5.py     # truth SMILES from the tier windows
py -3.14 -X utf8 analysis/deepseek/an_gen_gen.py --scenario warm  --procs 12   # then cold, colder
py -3.14 -X utf8 analysis/deepseek/an_gen_bench.py --scenario warm  --workers 12  # then cold, colder
py -3.14 -X utf8 analysis/deepseek/an_gen_leak.py      # anchor identity audit + hit provenance + overlap
py -3.14 -X utf8 analysis/deepseek/an_gen_oracle.py    # perfect-ranker ceiling
```

Artifacts (`analysis/deepseek/` only): `work/an_gen_products_{warm,cold,colder}.parquet`,
`work/an_gen_{warm,cold,colder}.json`, `work/an_gen_truth_smiles.csv`; scripts `an_gen_{peek,peek2,
peek3,peek4,peek5,gen,bench,leak,oracle}.py`. No files outside `analysis/deepseek/` were written; no
Kaggle, web, git push or submission.

## 9. What would flip this to GO

1. **A not-in-tier bench with spectral anchors** (adduct-resolved isobench retrieval or a held-out
   enveda split): if generation reaches ≥ 15 % of *those* truths at product-rank ≤ 5, a product-only
   insert form has no tier picks to displace there and could pay where the vote is empty. That is the
   single experiment this report could not run.
2. **A generator whose products are NOT anchor-shaped** (e.g. two-step or scaffold-jumping edits that
   lower the product's Tanimoto to its parent anchor): the crowd-out mechanism (§3) is a direct
   function of the one-edit similarity; weakening it weakens the harm. The closed two-step VT study
   (`big_class3` Idea 1) is the on-disk starting point.
3. **A gate that fires generation only when the vote is empty** — on this bench that population is the
   11 no-anchor queries, where generation is also empty; the gate needs population 1 to exist first.
