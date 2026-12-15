# AN-SELF — pseudo-labelled test-to-test anchors

**Verdict: NO-GO.** Adding test-to-test pseudo anchors to the shipped analog cell does not move the
metric. Under the shipped cell's own arithmetic (`max` aggregation) the change is
**Δ mrr25 = −0.0061 [−0.0155, +0.0000]**, **Δ mrr5 = −0.0038 [−0.0100, +0.0000]** (paired bootstrap,
4,000 draws). Under the task's literal `Σ cos⁴·Tanimoto` vote it is **Δ mrr25 = −0.0017 [−0.0075,
+0.0025]**, **Δ mrr5 = 0.0000**. Every gate setting that actually fires gives **exactly zero change**,
because the pseudo anchors it admits never win an insertion slot.

The mechanism is real but the labels are not. Replacing each pseudo label with the neighbour's *true*
structure (oracle, unshippable) moves warm mrr25 by +0.0025 (ns) and cold mrr25 by **+0.0548
[+0.0274, +0.0868]**. So the spectrum-to-spectrum channel carries genuine analogue signal; what it
cannot do is supply a correct structure, because the model's own rank-1 is right **2/100** times and
**the two correct labels sit on nodes with no spectral neighbour at τ=0.6**.

Secondary result worth keeping: the shipped cell aggregates with **max**, the task text says **sum**, and
sum is better — **Δ mrr5 = +0.0188 [+0.0050, +0.0338]** over the shipped arm on this bench.

---

## 1. What was measured

Bench and lists are the same as `an_cold.md` / `an_var.md`: `work/big_depth_population.parquet` (100
queries), `work/big_depth_tims_spectra.parquet`, truth SMILES from `work/siteloc/keys.parquet`
(98/100 resolvable). Base list = frozen v66 SIM ±10 ppm tier ranking (`rank_model`), identical to
`an_var.md`: base **mrr25 0.03016, mrr5 0.01350, top-1 2/100**.

Two baselines, both run through the same merge code (`analog_variants.merged_rank`, new structures at
output ranks 2,4,6,8,10, truncated to 25):

| arm | warm neighbours | cold neighbours |
|---|---|---|
| `train_amax` — shipped cell arithmetic (`max_j cos⁴_j·T`), top-5 train anchors | mrr5 **0.10667**, mrr25 0.22832 | mrr5 0.03792, mrr25 0.08215 |
| `train_sum` — literal `Σ_j cos⁴_j·T` | mrr5 0.12542, mrr25 0.26607 | mrr5 0.04417, mrr25 0.09949 |

`train_amax` reproduces `an_var.md`'s shipped number **0.10667 exactly** (gain 0.3555 × mrr5 =
**+0.03786**), which is the self-check that this harness is the shipped arithmetic. Warm = deployed
train anchors (`work/analog_var_neighbors_2ad.parquet`, 89/100 queries have ≥1, 61/100 get a truth
inside the merged 25). Cold = `an_cold_enveda_neighbors.parquet` (68/100 queries have ≥1).

Pseudo anchors are the notebook's own test-to-test edges: `build_graph`/`modified_cosine`, same adduct,
≥6 matched peaks. 2,990 scored pairs, max cosine 0.986; 57 edges ≥0.5 (53 queries), **23 edges ≥0.6
(33 queries, max degree 3)**, 16 ≥0.7 (27 queries). Each edge `(t, q)` contributes the entry
`(q's spectrum, q's base rank-1 structure)` as a weighted anchor for `t`, weight = `cos⁴` like a train
anchor, capped at the 5 strongest.

**Leak rule.** An anchor — train or pseudo — is dropped when its structure has the target truth's
competition metric identity (canon InChIKey-14 under tautomer canonicalisation + heavy-atom
composition). 0 train anchors matched, and the rule was applied to every pseudo anchor as well. It also
removes the "the neighbour's structure happens to *be* my truth" case, which is exactly the case a
self-training loop would be rewarded for; with 100 distinct bench truths it stayed rare.

**Gates** (all fitted without touching any arm delta): `gap_z = (s1−s2)/sd` of the base list, `z1` =
top-1 model score z, `agree` = Tanimoto(base rank-1, the query's nearest train anchor), plus a fitted
threshold that maximises base-label precision with ≥10 queries kept.

## 2. Results, warm (deployed train anchors)

Δ against the **shipped** arm (`train_amax`), mrr25/mrr5, paired 95% CI.

| arm | mrr25 | mrr5 | top-1 | top-5 | Δ mrr25 | Δ mrr5 |
|---|---|---|---|---|---|---|
| `train_sum` (no pseudo) | 0.26607 | 0.12542 | 0.02 | 0.53 | +0.0378 [+0.0120,+0.0645] | +0.0188 [+0.0050,+0.0338] |
| **`train_amax` (shipped)** | **0.22832** | **0.10667** | 0.02 | 0.47 | — | — |
| + pseudo, no gate, max | 0.22224 | 0.10292 | 0.02 | 0.45 | −0.0061 [−0.0155,+0.0000] | −0.0038 [−0.0100,+0.0000] |
| + pseudo, no gate, sum | 0.26440 | 0.12542 | 0.02 | 0.54 | −0.0017 [−0.0075,+0.0025] | 0.0000 |
| + pseudo, gated `gap_z` top 10/20/30, max | 0.22832 | 0.10667 | 0.02 | 0.47 | **0.0000** | **0.0000** |
| + pseudo, gated `gap_z` top 10/20/30, sum | 0.26607 | 0.12542 | 0.02 | 0.53 | 0.0000 | 0.0000 |
| + pseudo, fitted gate (gap_z ≥ 0.292, n=10), max | 0.22832 | 0.10667 | 0.02 | 0.47 | 0.0000 | 0.0000 |
| + pseudo, τ_nb 0.5 / 0.7, max | 0.22832 | 0.10667 | 0.02 | 0.47 | 0.0000 | 0.0000 |
| **oracle** labels, max | 0.22582 | 0.10542 | 0.02 | 0.47 | −0.0025 [−0.0138,+0.0093] | −0.0013 [−0.0088,+0.0063] |
| **oracle** labels, sum | 0.26857 | 0.12667 | 0.02 | 0.54 | +0.0025 [−0.0075,+0.0150] | +0.0013 [−0.0038,+0.0075] |
| pseudo-only, oracle labels, max | 0.10550 | 0.04875 | 0.00 | 0.22 | −0.1228 [−0.1757,−0.0691] | −0.0579 [−0.0850,−0.0313] |
| pseudo-only, model labels | 0.00000 | 0.00000 | 0.00 | 0.00 | −0.2283 | −0.1067 |

Label permutation control (3 fixed-seed shuffles of which neighbour supplies which label, same gate) is
**bit-identical to the unshuffled gated arm** — the arm has no effect to destroy.

## 3. Results, cold (test-only train neighbours)

| arm | mrr25 | mrr5 | top-5 | Δ mrr25 | Δ mrr5 |
|---|---|---|---|---|---|
| `train_sum` (no pseudo) | 0.09949 | 0.04417 | 0.19 | +0.0173 [−0.0002,+0.0383] | +0.0063 [−0.0025,+0.0175] |
| **`train_amax` (shipped)** | **0.08215** | **0.03792** | 0.17 | — | — |
| + pseudo, no gate, max | 0.05590 | 0.02417 | 0.10 | −0.0263 [−0.0463,−0.0100] | −0.0138 [−0.0250,−0.0050] |
| + pseudo, no gate, sum | 0.07407 | 0.03167 | 0.12 | −0.0254 [−0.0479,−0.0067] | −0.0125 [−0.0238,−0.0025] |
| + pseudo, gated `gap_z` top 10, max | 0.08215 | 0.03792 | 0.17 | 0.0000 | 0.0000 |
| + pseudo, gated `gap_z` top 10, sum | 0.09882 | 0.04417 | 0.19 | −0.0007 [−0.0020,+0.0000] | 0.0000 |
| **oracle** labels, max | 0.14440 | 0.06667 | 0.29 | **+0.0623 [+0.0342,+0.0950]** | **+0.0288 [+0.0138,+0.0450]** |
| **oracle** labels, sum | 0.15424 | 0.07042 | 0.30 | **+0.0548 [+0.0274,+0.0868]** | +0.0263 [+0.0125,+0.0425] |
| pseudo-only, oracle labels, max | 0.10550 | 0.04875 | 0.22 | +0.0234 [−0.0242,+0.0717] | +0.0108 [−0.0129,+0.0354] |

Where the cold arm has room (68/100 queries have a train neighbour), ungated pseudo anchors actively
**hurt** — significantly, both aggregations. Cold is also where the oracle pays: the channel is worth
+0.055 mrr25 if the labels are right, and we cannot make them right.

## 4. Why the labels fail

| quantity | value |
|---|---|
| pseudo anchor pairs admitted (τ_nb 0.6, no gate) | 46 pairs, 33 targets |
| … whose label is the target's own truth | **0 / 46** |
| … whose label has the same metric identity as the truth | 0 / 46 (all wrong) |
| Tanimoto(label, target truth), median | **0.157**, 0/46 ≥ 0.4 |
| same, when the label is the neighbour's true structure (oracle) | median **0.390**, 20/46 ≥ 0.4 |
| base rank-1 exact on the bench | **2 / 100** |
| … those two queries' spectral degree at τ=0.6 | **0** (their 76/80 pairs are all < 0.6) |

Pseudo labels are not "slightly wrong analogues". The base rank-1 pick is a same-formula tier isomer
(median Tanimoto 0.149 to the truth), so the pseudo pool is 98 % wrong by construction, and the two
labels that *are* right are not on the graph at all. No gate can fix a pool whose label precision
ceiling is 2 %.

The gate table says the same thing from the other side — even an unlimited gate delivers no correct
labels, and every signal that fires delivers none:

| gate | queries kept | base-label precision | pseudo pairs delivered | correct labels |
|---|---|---|---|---|
| none | 100 | 0.02 | 46 | **0** |
| `gap_z` top 10 % | 10 | 0.10 | 7 | 0 |
| `gap_z` top 20 % | 20 | 0.05 | 13 | 0 |
| `z1` top 10 % | 10 | 0.10 | 7 | 0 |
| `agree` ≥ 0.3 | 11 | 0.18 | 1 | 0 |
| `agree` ≥ 0.4 | 3 | 0.67 | **0** | 0 |
| oracle gate (all 100) | 100 | 1.00 | 46 | 46 |

`agree` is the only signal that ever isolated a correct label (0.67 at n=3), and at that threshold the
graph is empty. The base confidence margin `gap_z` top decile has 10 % precision — the two correct
labels sit at 0.398 and 0.458, i.e. mid-distribution, not in the tail.

## 5. Design choices and what moved them

Defaults named, then moved by a fact about this project (`ANTIALGORITHM.md`):

- **Default pseudo-label = the model's rank-1.** Moved to a second, oracle-labelled arm once stage 1
  showed rank-1 exact 2/100 and median Tanimoto 0.149. That arm is what separates "the channel is
  empty" from "the labels are empty" — and it says the channel is fine.
- **Default confidence = the list margin.** Moved to `agree` (rank-1 vs the query's train anchors)
  because `gap_z` top-decile precision is 10 % and the only two correct labels are not in it. `agree`
  reaches 0.67 but at n=3, so it does not rescue the gate either.
- **Default aggregation = sum** (task text) vs **max** (shipped cell, `_analog_score_one`). Measured
  both: sum beats max by +0.0188 mrr5 [+0.0050, +0.0338], while pseudo anchors change nothing under
  either. The aggregation question is worth acting on; the pseudo-anchor question is not.
- **Default scoring of a test-to-test edge = its cosine.** Kept, but took the label from the
  neighbour's rank-1 rather than any library structure, because the notebook's graph has no library
  handle — which is precisely what makes the labels circular.

## 6. Limitations

- The bench base is the raw v66 tier order (mrr5 0.0135). The deployed list scores 0.514 on this bench
  (`an_var.md` §4), so "base rank-1 is wrong 98 % of the time" is a property of *this* base, not
  necessarily of production. But the task defines pseudo anchors on the bench's own queries, and on
  the bench's base the label supply is empty — so the verdict is about the bench path, and the
  production path would need its own measurement at its own base accuracy.
- 100 queries, 23 usable edges, 46 pseudo pairs: CIs are wide (a ±0.015 mrr25 arm is indistinguishable
  from zero), and the cold oracle result is the only significant positive.
- Oracle labels are the neighbour's *true* structure, an asset the analog cell does not read. Treat
  +0.055 as an upper bound on the channel, not as a reachable number.
- Pseudo labels come from the same frozen model as the base list, so their errors are correlated with
  the base's errors — a better gate cannot decorrelate them.
- The merge inserts at ranks 2,4,6,8,10, so analog entries can never be rank 1; top-1 stays at the
  base's 0.02 in every arm by construction.

## 7. What would change the verdict

Only one lever is missing: a label source that is not the same model. If base top-1 on the bench were
≥25 % exact *and* those queries carried graph edges, the gated arm would have something to add; today
the measured ceiling with 100 % oracle labels is +0.0025 mrr25 warm / +0.0548 cold, and with real
labels it is 0. Until then the analog channel should stay a **reranker over injected candidate
structures** (`an_var.md`), not a **label source for self-training**.

---

### Reproduce

```
py -3.14 -X utf8 analysis/deepseek/an_self_stage1.py --workers 6      # model pass -> work/an_self/cache
py -3.14 -X utf8 analysis/deepseek/an_self_pairs.py                   # test-test graph -> pairs.parquet
py -3.14 -X utf8 analysis/deepseek/an_self_stage2.py                  # warm arms -> stage2.json
py -3.14 -X utf8 analysis/deepseek/an_self_stage2.py --nb an_cold_enveda_neighbors.parquet --tag _cold
py -3.14 -X utf8 analysis/deepseek/an_self_probe4.py                  # base rank-1 / gate probe
py -3.14 -X utf8 analysis/deepseek/an_self_gates.py                   # gate -> pseudo pool table
py -3.14 -X utf8 analysis/deepseek/an_self_graph.py                   # graph degree stats
py -3.14 -X utf8 analysis/deepseek/an_self_tables.py                  # tables quoted above
```

Artifacts in `analysis/deepseek/work/an_self/`: `stage1_meta.parquet`, `pairs.parquet`,
`base_top1.parquet`, `gate_probe.parquet`, `arm_ranks{,_cold}.parquet`, `arm_bench_rank{,_cold}.parquet`,
`detail{,_cold}.parquet`, `stage2{,_cold}.json`, `graph_stats.json`.
