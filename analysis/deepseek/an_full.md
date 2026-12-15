# AN_FULL — the fused full-tier analogue as a buildable cell

**Verdict: NO-GO.** The fused variant is real (`an_var.md`: 0.24883 mrr5, +0.08833 headline), and its
neural stage is **not** expensive — **1.11 s/task, +108 s** on the deployed 982 s cell, because the
analogue vote has already paid the 8.9 s of window parse + fingerprint. What kills it is the
**marginal** value. Split by what each part contributes:

| design | needs the tier model? | new reads | ΔMRR@25 warm | Δ headline warm | Δ headline cold |
|---|---|---|---|---|---|
| reorder the shipped list's tail by the analogue vote | **no** | none | **+0.0187** [+0.0119,+0.0258] | **+0.0044** | +0.0010 |
| row 1, but with rank 1 free (promotion) | no | none | +0.1750 | +0.0322 | — (spends `lock1`) |
| choose the 5 inserted keys by `z(model)+z(vote)` | **yes** | `final_model.pt` | **+0.0265** [+0.0058,+0.0486] | **+0.0049** | +0.0013 |
| add the model *inside* the reorder | yes | same | **+0.0041** [−0.0042,+0.0125] | +0.0008 | +0.0005 |
| select by the fusion **and** reorder by it | yes | same | **−0.0285** [−0.0606,+0.0034] | −0.0057 | −0.0025 |

The model's whole contribution over the free patch is the difference between rows 1 and 3:
**+0.0079 MRR@25, +0.0004 headline** — far inside the noise of either arm. Adding the model to the
ordering, where it can be measured directly, makes the list *worse* (+0.0187 → +0.0041). And 0.0049
is a third of the +0.015 bar, with the cold CI on zero.

So the answer to "what is the cheapest version that ships" is: **not this one.** The cheapest form of
the fusion is also the least valuable, and the free form already captures 70 % of its gain.

---

## 1. The result I am building on, and what it actually costs

`an_var.md` §1/§3: the arm `fuse1_pow1` scores the whole ±10 ppm tier window as
`z(model) + 1.0·z(analogue vote)`, takes the top 25, and reaches **mrr5 0.24883 / +0.08833**, top-1
0.42. §3 rejects shipping it because it needs a full-tier neural stage and because it throws away the
pipeline's list. The stage is the part this task asks me to redesign.

The cost, measured (`an_full_cost.py`, one torch thread, the same box as `an_time.md`):

| rows scored by the model | seconds | per row |
|---|---|---|
| 25 | 0.0033 | 132 µs |
| 100 | 0.0080 | 80 µs |
| 1,000 | 0.0968 | 97 µs |
| 5,000 | 0.3822 | 76 µs |
| 15,103 (the mean window, `an_full_bench.py`) | **1.1191** | 74 µs |
| 30,000 | 2.1627 | 72 µs |

In the bench, scoring the window adds **t_model = 1.11 s** to a task that already spends **t_fp =
8.91 s** parsing, canonicalising and fingerprinting the same 15,103 rows (1.11 s on an idle box,
1.32–1.40 s in a loaded rerun; the table above is the idle measurement, so +108 s is the floor and
+137 s the observed ceiling). The deployed arithmetic
(`an_time.md` §1: 391 tasks, 6.03 s/task, 982 s at 4 workers) therefore becomes

| stage | serial | 4 workers | share of the 5,400 s budget |
|---|---|---|---|
| shipped analogue cell | 2,749 s | 982 s | 18.2 % |
| + full-window neural stage | +434 s | **+108 s** | **20.2 %** |
| + top-25 neural stage | +1.3 s | +0.3 s | 18.2 % |

Two consequences. The premise "needs a full-tier neural stage" is true about structure and false
about cost — the parse/fingerprint pass the vote already does is 8× the model pass. And the choice
between the two options in the task is worth 108 s out of 5,400, i.e. 2 % of the budget, so it cannot
be decided on time; it has to be decided on what it buys (§4), and it does not buy much.

Memory is the only new load: keeping the window fingerprints to score them costs 15,103 × 2,048 ×
4 B = **124 MB per worker**, 0.5 GB at four workers. The notebook's memory guard
(`_NNET_MIN_FREE_GB = 2.0` in the network cell) halts a stage below 2.0 GB free RAM; on Kaggle's
13–16 GB the 0.5 GB is 3–4 % of free memory, but it is the largest new allocation the cell would
make. The top-25 form keeps 25 rows = 200 KB.

## 2. Design: default named first, then moved

Every choice below is the *default* a reasonable implementer would take, the project fact that moved
it, and what the move measured. The numbers are warm `mrr5`/`MRR@25` deltas against the shipped cell.

| # | default | chosen | fact about this project | measured |
|---|---|---|---|---|
| 1 | replace the 25-list with the fused order (`an_var`'s arm) | use the fusion only to choose the 5 keys the shipped cell inserts; keep the base order | the bench base is the raw tier order (mrr5 0.0135) while the live list scores 0.514; insertion keeps 20 of 25 rows, replacement discards all of them (`an_var` §3, `stack.md`) | replacement mrr5 0.2488 vs base 0.0135, unpriceable against a 0.514 list; selector arm mrr5 0.1204 vs shipped 0.1067, i.e. +0.0265 MRR@25 priced on the list it edits |
| 2 | score the whole window with the model | score only the **top-25 rows of the analogue vote** | the vote has already fingerprinted the window (8.9 of 10 s), so the model is the only marginal cost, and only rows that can reach one of 5 slots matter | pool-25 +0.0230 vs full +0.0265 MRR@25, inside the CI; 108 s saved |
| 3 | reorder the list by the fused score (option B as stated) | reject it | rank 1 is the pipeline's `lock1` slot (`stack.md`), and on this bench rank 1 is worth 1–2 %, so any promotion looks free here and cannot be priced | option B −0.190 MRR@25; with rank 1 free, +0.175, all of it from promotion |
| 4 | let the model rank the rows already in the list | rank them with the **analogue vote alone**, or not at all | the shipped list's tail is populated by the analogue insertions (`an_var` §2c), so the vote — not the tier model — is the relevant judge of order, and the merge's interleaving is doing real work | pin-1 reorder: vote +0.0187, vote+model +0.0041, model alone −0.0135; the fully fused list re-sorted by the fusion −0.0285 |
| 5 | use any cheap second signal on the tier (PubChem popularity is the obvious one) | use the spectrum model | popularity + vote selects **worse** than the vote alone | `ins_pop1` −0.0237 MRR@25 warm [−0.0488,−0.0004], −0.0254 cold [−0.0483,−0.0052] |

Choice 2 is the "cheapest version" the task asks for; it survives (top-25 loses nothing measurable
against the whole window). Choice 1 is what makes the arm comparable at all. Choice 4 is the finding
that decides the report: once the model is used where it can be measured — ordering rows that are
already in the list — it hurts.

## 3. Bench, arms, leak status

| item | value |
|---|---|
| bench | `big_depth`: the same 100 held-out sanpier-validation timsTOF class-3 truths as `an_cold.md` / `an_var.md`, ±10 ppm PubChem tier window (15,103 rows/molecule mean) |
| warm neighbours | `work/analog_var_neighbors_2ad.parquet` — deployed library rules, keep-8, `[M+H]+`/`[M-H]-`; 89/100 queries keep ≥1 anchor |
| cold neighbours | `work/an_cold_enveda_neighbors.parquet` — the same retrieval with every `enveda-180` row deleted (`an_cold.md` §1); 68/100 queries keep ≥1 anchor |
| tier / neural score | `ext/sanpier__casmi-spectrum-model-v1/best_validation_model.pt` (the public pipeline's checkpoint, 3-spectrum mean query embedding, `fp_score_weight` 2.0), scored over the window in 1,024-row batches |
| checkpoint control | the same bundle's `final_model.pt` refit (`an_full_warm_fit.json`) |
| base list | top-25 distinct tier keys by that score — the bench's stand-in for the pipeline's 25, mrr5 **0.01350** |
| metric | `mrr5 = mean(1/(2r) for r ≤ 5)`, `gain = 0.4·(796/897)·mrr5 = 0.35496·mrr5` (the `analog.md`/`an_slots.md` convention; `an_var.md` rounds it to 0.3555); `MRR@25 = mean(1/r for r ≤ 25)`; paired bootstrap, 4,000 draws, paired on molecules against `shipped_cos4` |
| leak status | the neighbour parquets are the leak-checked ones from `an_var`/`an_cold` (truth's own InChIKey-14 and its tautomer/stereo re-key removed). The tier and the neural scores are PubChem structures, not train rows, so the stage adds no identity channel; warm still carries the near-identical anchors `an_cold.md` §2 quantified (96.2 % of warm anchors), which is why cold is reported beside it |

Arms, all with the shipped slot arithmetic (5 new keys at output ranks 2,4,6,8,10, base order
otherwise, 25-cap):

| arm | what it does | reads |
|---|---|---|
| `shipped_cos4` | the shipped cell: top-5 by `amax`, `w = max(0,modcos)**4` | — |
| `shipped_cos1` | the same with linear `cos` (`an_var` §2b) | — |
| `ins_full1` | insert the top-5 keys of the **full-window** fusion `z(model)+z(amax)` not already in the base list | `final_model.pt` |
| `ins_1_poolN` | the same, with both z-scores computed **only inside the top-N rows of the analogue vote** (N = 25, 50, 100, 250, 1000, 5000) | `final_model.pt` |
| `ins_next5` | control: insert the model's own next five rows (base ranks 26–30) | `final_model.pt` |
| `ins_pop1` | control: insert the top-5 of `z(popularity)+z(amax)` | pop prior |
| `within1` | **option B**: reorder the base 25 by `z(1/(1+rank)) + z(amax)`; no new rows | — |
| `within1_after` | option B applied to the shipped output, rank 1 free | — |
| `within1_after_pin1/2/3` | the same, with 1/2/3 leading positions pinned | **none** |
| `within1_after_pin1_m` / `_m0` | the pin-1 reorder **with the tier score added** (with / without the list prior) | `final_model.pt` |
| `insfull_reorder_pin1` | select the 5 keys by the fusion **and** sort the merged 25 by it (pin 1) | `final_model.pt` |
| `rep_full1` | reference: replace the list by the full-window fusion (= `an_var`'s `fuse1_pow1`) | `final_model.pt` |
| `rank_model` | the base list itself | — |

Reproduction: `shipped_cos4` = **mrr5 0.10667 / gain +0.03786** and `rep_full1` = **0.24883 /
+0.08833**, the same two numbers `an_var.md` reports to five decimals, from the same neighbour file.

## 4. Results

### Warm (`an_full_warm3.json`; 89/100 with anchors; shared arms equal the other runs to five decimals)

| arm | top-1 | top-5 | top-25 | mrr5 | gain | MRR@25 | ΔMRR@25 vs shipped [95 %] | Δmrr5 [95 %] |
|---|---|---|---|---|---|---|---|---|
| `rep_full1` (reference) | 0.42 | 0.62 | 0.72 | 0.24883 | +0.08833 | 0.5078 | +0.2794 [+0.2203,+0.3381] | +0.1422 [+0.1118,+0.1722] |
| `ins_full1` | 0.02 | 0.51 | 0.63 | 0.12042 | +0.04274 | 0.2548 | **+0.0265 [+0.0058,+0.0486]** | **+0.0138 [+0.0025,+0.0263]** |
| `ins_1_pool250` | 0.02 | 0.49 | 0.63 | 0.11792 | +0.04186 | 0.2532 | +0.0248 [+0.0055,+0.0459] | +0.0113 [+0.0000,+0.0238] |
| `ins_1_pool25` | 0.02 | 0.49 | 0.60 | 0.11917 | +0.04230 | 0.2513 | +0.0230 [+0.0004,+0.0468] | +0.0125 [−0.0013,+0.0263] |
| **`within1_after_pin1`** (free) | 0.02 | 0.54 | 0.61 | 0.11917 | +0.04230 | 0.2470 | **+0.0187 [+0.0119,+0.0258]** | **+0.0125 [+0.0068,+0.0183]** |
| `shipped_cos1` | 0.02 | 0.50 | 0.61 | 0.11417 | +0.04052 | 0.2407 | +0.0123 [−0.0032,+0.0294] | +0.0075 [−0.0013,+0.0175] |
| `within1_after` (rank 1 free) | 0.33 | 0.54 | 0.61 | 0.19733 | +0.07005 | 0.4034 | +0.1750 [+0.1329,+0.2192] | +0.0907 [+0.0694,+0.1127] |
| **`shipped_cos4` (baseline)** | 0.02 | 0.47 | 0.61 | 0.10667 | +0.03786 | 0.2283 | — | — |
| `within1_after_pin2` | 0.02 | 0.48 | 0.61 | 0.11267 | +0.03999 | 0.2436 | +0.0153 [+0.0097,+0.0215] | +0.0060 [+0.0031,+0.0095] |
| `within1_after_pin1_m` (+model) | 0.02 | 0.47 | 0.61 | 0.10892 | +0.03866 | 0.2325 | +0.0041 [−0.0042,+0.0125] | +0.0023 [−0.0036,+0.0075] |
| `within1_after_pin3` | 0.02 | 0.47 | 0.61 | 0.10667 | +0.03786 | 0.2332 | +0.0049 [+0.0022,+0.0079] | +0.0000 [+0.0000,+0.0000] |
| `within1_after_pin2_m` (+model) | 0.02 | 0.47 | 0.61 | 0.10767 | +0.03822 | 0.2311 | +0.0027 [−0.0029,+0.0085] | +0.0010 [−0.0042,+0.0058] |
| `ins_pop1` (control) | 0.02 | 0.39 | 0.54 | 0.09292 | +0.03298 | 0.2047 | −0.0237 [−0.0488,−0.0004] | −0.0138 [−0.0288,+0.0013] |
| `insfull_reorder_pin1` (fused select + fused sort) | 0.02 | 0.41 | 0.63 | 0.09067 | +0.03218 | 0.1998 | −0.0285 [−0.0606,+0.0034] | −0.0160 [−0.0339,+0.0012] |
| `within1_after_pin1_m0` (model, no prior) | 0.02 | 0.45 | 0.61 | 0.10058 | +0.03570 | 0.2148 | −0.0135 [−0.0380,+0.0101] | −0.0061 [−0.0208,+0.0077] |
| `within1` (option B) | 0.02 | 0.07 | 0.09 | 0.01850 | +0.00657 | 0.0382 | −0.1902 [−0.2357,−0.1437] | −0.0882 [−0.1117,−0.0643] |
| `ins_next5` (control) | 0.02 | 0.04 | 0.09 | 0.01350 | +0.00479 | 0.0295 | −0.1988 [−0.2419,−0.1577] | −0.0932 [−0.1153,−0.0717] |
| `rank_model` | 0.02 | 0.04 | 0.10 | 0.01350 | +0.00479 | 0.0302 | −0.1982 [−0.2415,−0.1565] | −0.0932 [−0.1153,−0.0717] |

### Cold (`an_full_cold3.json`, library without `enveda-180`, 68/100 with anchors)

| arm | top-1 | top-5 | top-25 | mrr5 | gain | MRR@25 | ΔMRR@25 vs shipped [95 %] | Δmrr5 [95 %] |
|---|---|---|---|---|---|---|---|---|
| `rep_full1` (reference) | 0.12 | 0.25 | 0.32 | 0.08658 | +0.03073 | 0.1800 | +0.0979 [+0.0586,+0.1419] | +0.0487 [+0.0288,+0.0712] |
| `ins_1_pool250` | 0.01 | 0.19 | 0.26 | 0.04292 | +0.01523 | 0.0934 | +0.0113 [−0.0028,+0.0285] | +0.0050 [−0.0025,+0.0138] |
| `ins_full1` | 0.01 | 0.19 | 0.27 | 0.04167 | +0.01479 | 0.0917 | **+0.0096 [−0.0039,+0.0267]** | +0.0038 [−0.0038,+0.0125] |
| `ins_1_pool25` | 0.01 | 0.19 | 0.26 | 0.04167 | +0.01479 | 0.0909 | +0.0088 [−0.0063,+0.0267] | +0.0038 [−0.0038,+0.0138] |
| **`within1_after_pin1`** (free) | 0.01 | 0.18 | 0.23 | 0.04083 | +0.01449 | 0.0868 | **+0.0047 [−0.0020,+0.0108]** | +0.0029 [−0.0021,+0.0079] |
| **`shipped_cos4` (baseline)** | 0.01 | 0.17 | 0.23 | 0.03792 | +0.01346 | 0.0822 | — | — |
| `within1_after_pin2` | 0.01 | 0.18 | 0.23 | 0.04058 | +0.01441 | 0.0866 | +0.0044 [−0.0011,+0.0097] | +0.0027 [−0.0021,+0.0073] |
| `within1_after_pin1_m` (+model) | 0.01 | 0.18 | 0.23 | 0.03933 | +0.01396 | 0.0828 | +0.0007 [−0.0021,+0.0038] | +0.0014 [+0.0000,+0.0038] |
| `within1_after_pin1_m0` (model, no prior) | 0.01 | 0.15 | 0.23 | 0.03517 | +0.01248 | 0.0772 | −0.0049 [−0.0193,+0.0085] | −0.0028 [−0.0119,+0.0058] |
| `ins_pop1` (control) | 0.01 | 0.11 | 0.19 | 0.02417 | +0.00858 | 0.0567 | −0.0254 [−0.0483,−0.0052] | −0.0138 [−0.0263,−0.0025] |
| `insfull_reorder_pin1` (fused select + fused sort) | 0.01 | 0.13 | 0.27 | 0.03083 | +0.01094 | 0.0736 | −0.0085 [−0.0289,+0.0109] | −0.0071 [−0.0200,+0.0050] |
| `within1` (option B) | 0.01 | 0.04 | 0.08 | 0.01125 | +0.00399 | 0.0259 | −0.0562 [−0.0922,−0.0233] | −0.0267 [−0.0450,−0.0100] |
| `ins_next5` (control) | 0.01 | 0.03 | 0.08 | 0.00850 | +0.00302 | 0.0195 | −0.0627 [−0.0946,−0.0342] | −0.0294 [−0.0454,−0.0153] |

The `insfull_reorder_pin1` rows come from `an_full_warm4.json` / `an_full_cold4.json`; every shared
arm is identical to five decimals in those files.

### Checkpoint control (warm, `final_model.pt` refit as the tier scorer)

`shipped_cos4` 0.09083, `ins_full1` **0.09833, ΔMRR@25 +0.0186 [+0.0028,+0.0367]**, `ins_1_pool25`
+0.0083 [−0.0133,+0.0308], `within1_after_pin1` +0.0315 [+0.0201,+0.0436], `ins_pop1` 0.07708
(−0.0215 [−0.0458,+0.0016]). The selection direction replicates on a different checkpoint of the
same architecture, at about half the size; the free reorder replicates and grows; the popularity
control stays negative there too.

## 5. What the numbers say

1. **The stage is cheap; that is not the problem.** Full window +108 s, top-25 +0.3 s, on a cell that
   already spends 982 s. The restriction costs nothing and buys nothing (+0.0265 → +0.0230 MRR@25,
   inside the CI). If a neural tier stage is ever built, build the full one.
2. **The fusion must not own the list.** Using it to select the five inserted keys beats the shipped
   cell; using it to replace the list is `an_var`'s +0.0883, which says nothing about a 0.514 list
   whose bench-base mrr5 is 40× lower.
3. **Most of the gain is free.** Reordering the shipped list's tail by the analogue vote — no model,
   no new read, ~10 lines — gives +0.0187 MRR@25 [+0.0119,+0.0258], 70 % of the selector's +0.0265.
   This is the same lever `an_var` §2c priced as "insert at 2,3,4,5,6" (+0.0419 against +0.0379
   exact, i.e. +0.004 headline): two independent implementations agree on +0.004.
4. **Where the model is measurable, it is negative.** Adding `z(model)` to the free reorder drops it
   from +0.0187 to +0.0041 warm and from +0.0047 to +0.0007 cold; without the list prior it goes to
   −0.0135. And the complete design — select the five keys by the fusion, then sort the whole 25 by
   the fusion — is **worse than the shipped cell**: −0.0285 MRR@25 [−0.0606,+0.0034] warm, −0.0085
   cold. The merge's interleaving at ranks 2,4,6,8,10 is doing real work; any global re-sort by the
   model throws it away.
5. **So the model's entire value is key selection, and it is +0.0004.** Best model design (+0.0049
   headline) minus best free design (+0.0044) = **+0.0079 MRR@25 / +0.0004 headline** — a non-nested
   design comparison, and smaller than either arm's own uncertainty.
6. **Option B as stated is a loss.** Reordering the base 25 (no analogue rows in it) gives −0.190
   MRR@25 warm, −0.056 cold; its only positive form promotes rank 1 and spends `lock1` (+0.175
   MRR@25, top-1 0.02 → 0.33).
7. **The gain is the model's chemistry, not "a second opinion".** `ins_pop1` is negative in both
   regimes (−0.0237 warm [−0.0488,−0.0004], −0.0254 cold [−0.0483,−0.0052]). Popularity is the only
   free prior the notebook has for a tier row and it makes the selection worse.
8. **Everything is warm-driven.** +0.0265 warm vs +0.0096 cold for the selector; +0.0187 vs +0.0047
   for the free reorder — the same 3–4× attenuation `an_cold.md` found for the base arm.

## 6. Verdict: NO-GO

- **Bar.** `budget.md`: a patch must add +0.015 headline. Best model form: **+0.0049** warm
  (+0.0013 cold). Best free form: **+0.0044** warm (+0.0010 cold). Both are at best a third of it.
- **Marginal value of the neural stage: +0.0004 headline**, the gap between those two designs and
  smaller than either arm's uncertainty. Building, checkpointing and guarding a model forward to buy
  +0.0004 — while the same model *hurts* the ordering it can be measured on — is not a trade.
- **Resolution.** The selector's mrr5 delta is +0.0138 with a CI half-width of 0.012 against a +0.015
  bar; this bench cannot separate effect from bar. That alone forbids a submission.
- **Cold.** Selector +0.0096 [−0.0039,+0.0267]: CI on zero. Free reorder +0.0047 [−0.0020,+0.0108]:
  also on zero. Both behave like the shipped cell — they need the query's chemical neighbourhood.
- **Read rule.** Independently of the numbers, the selecting form needs `BUNDLE/final_model.pt` +
  `config.json`, `torch`, and the bundle's `model`/`features` modules — the collision
  `neural_scores.py` works around with a private namespace. The analogue cell reads none of that, so
  the selecting form is not drop-in either.
- **Option B is negative** and its one positive form spends `lock1`.

If the project wants the crumb, §7a is the free ten lines and it is the only part of this design that
is both positive and rule-compliant. If the read rule is relaxed and a real 25-list exists, §7b is the
version to build — but §8 says why it still would not clear the bar.

## 7a. The free version (rule-compliant, ~10 lines, no new reads)

`_analog_score_one` already returns **every** window row as `(score, smiles)` sorted by score, and
`_analog_overlay` builds `merged = _analog_merge(base, new)` from it. So the score of every row that
came out of the window is already in `cands`; reordering needs no model, no new file and no new pass:

```python
smap = {canon(smi): score for score, smi in cands}          # already computed, already returned
tail, old = merged[1:], merged[1:]                           # keep the pipeline's rank-1 leader
pos = [i for i, smi in enumerate(tail) if canon(smi) in smap]
if len(pos) >= 2:                                            # only rows with a vote score move
    ranked = sorted(pos, key=lambda i: -smap[canon(old[i])])
    for slot, i in zip(pos, ranked):
        tail[slot] = old[i]
merged = [merged[0]] + tail
```

Any exception leaves `submission.csv` untouched through the cell's existing fail-closed path.
Measured: +0.0187 MRR@25 warm [+0.0119,+0.0258], +0.0047 cold [−0.0020,+0.0108] → **+0.0044 /
+0.0010 headline**. It is the same effect `an_var` §2c already declined at +0.004.

**Caveat that shrinks it in the live cell.** On the bench the base list is the model's top-25 *of the
window*, so all 25 rows have a vote score. In the live pipeline the base list is the submission's own
25, and some of those structures may fall outside the ±10 ppm window (they passed earlier filters on a
different tolerance). Those rows have no score and, under the `if` above, keep their slot — so the
live effect is bounded above by the measured one, and unmeasured. That is a second reason this is a
crumb and not a patch.

## 7b. The version I would build if the read rule were relaxed

`_analog_score_one` already loops every window row, fingerprints it and computes `amax`. Three
changes, ~25 lines, all inside that loop:

```python
# 1. keep the top-N (by amax) rows' fingerprints while scanning the window
#    heap of (amax, canon, fp) with N=25; no full-window array, no extra parse
# 2. after the loop: za = z(amax over the pool); zm = z(model over the same pool fps)
#    fused = zm + za; order = pool keys by fused
# 3. return the top-5 fused keys not in the base list, in fused order, for the unchanged
#    _analog_merge positions (2,4,6,8,10)
```

Guards in the shipped cell's style: no `BUNDLE/final_model.pt` (or a `config.json` mismatch) → return
the shipped pure-`amax` order, status `applied` unchanged; any torch/RDKit exception → the existing
`failed closed: original bytes kept` path; the deadline is checked before the model pass; the pool is
capped at 25 rows, so added memory is 200 KB and added time 3 ms/task. On Kaggle, verify that
`globals()['BUNDLE']` still points at a bundle with `final_model.pt` + `config.json` at cell 30, and
that the import uses a private module name (`_casmi_own.model`) so it cannot shadow the public
engines' `model`/`features`. Note the notebook's `BUNDLE` at that point is the `_swap_to_ours` private
bundle, not the `sanpier` checkpoint priced here (§4 checkpoint control, §8.3).

## 8. What would flip this to GO

1. **A real 25-list for the bench molecules** (a pipeline `submission.csv`). Then both designs are
   priced against the list they edit, not against a tier order whose top-25 is 1.35 % mrr5, and
   +0.0265 becomes a submission delta in the same units as the shipped cell's own gain.
2. **A larger bench does not rescue it.** At 100 molecules the selector's mrr5 delta is +0.0138 with a
   ±0.0119 half-width and the bar is +0.015, *above the point estimate*; scaling to 500 gives a CI of
   roughly [+0.009,+0.019], still straddling the bar with the point estimate 0.001 short. The effect
   is small; only item 1 changes it.
3. **A v80-tier score on the bench.** The notebook's `BUNDLE` is the refit/private swap, not the
   `sanpier` checkpoint priced here; the checkpoint control shows the selection effect survives a
   refit at half size, but the deployed scorer's tier behaviour is unmeasured.
4. **A reason to believe the model's ordering is good on a real 25-list.** It is not on this bench
   (+0.0187 → +0.0041), and that is the specific mechanism the fusion would exploit.

## 9. Files

| file | content |
|---|---|
| `an_full_bench.py` | the arms: shipped, full-window fusion, pool-N fusion, next-5, popularity, option B (free, pinned, model-added), fused list re-sorted by the fusion, merge exact |
| `an_full_cost.py` / `work/an_full_cost.json` | marginal model cost vs rows scored |
| `work/an_full_warm3.json`, `work/an_full_cold3.json`, `work/an_full_warm_fit.json` | per-arm ranks, bootstrap pairs, per-task `t_fp`/`t_model` (all rows of §4 except the re-sorted fused arm) |
| `work/an_full_warm4.json`, `work/an_full_cold4.json` | the same with `insfull_reorder_pin1` added; shared arms identical |
| `an_full_table.py`, `an_full_extract.py`, `an_full_check.py`, `an_full_baseci.py` | table / report-number extraction (incl. headline-unit conversion), and the one bootstrap pair the bench does not store (base list vs shipped) |
| `an_full_cells.py`, `an_full_grep2.py`, `an_full_peek.py` | notebook cell dump, bundle/global inspection, parquet schema peek |
| `work/an_full_cell17.txt`, `work/an_full_cell27.txt`, `work/an_full_cell29.txt`, `work/an_full_cell30.txt` | the cells this design has to fit into |

Reproduce (this box, `py -3.14 -X utf8`, ~5–8 min per run at 4–6 workers):

```
py analysis/deepseek/an_full_bench.py --nb analog_var_neighbors_2ad.parquet --out an_full_warm3.json --workers 4
py analysis/deepseek/an_full_bench.py --nb an_cold_enveda_neighbors.parquet --out an_full_cold3.json --workers 4
py analysis/deepseek/an_full_bench.py --nb analog_var_neighbors_2ad.parquet --out an_full_warm_fit.json --workers 4 --ckpt final_model.pt
py analysis/deepseek/an_full_cost.py
```

No files outside `analysis/deepseek/` were written; no Kaggle, web, git push, submission or NIST.

## 10. Ten-line summary

1. Verdict NO-GO: the fused arm pays only when it replaces the 0.514 list, and that is unpriceable.
2. The neural stage is cheap: 1.11 s/task, +108 s on 982 s (18.2 % → 20.2 % of 5,400 s).
3. The vote already pays 8.91 s of window parse + fingerprint; the model is the thin add-on.
4. Splitting the design: a free tail reorder by the vote gets +0.0187 MRR@25 / +0.0044 headline.
5. Selecting the 5 inserted keys with the model gets +0.0265 MRR@25 / +0.0049 headline.
6. The model's entire contribution over the free patch is +0.0079 MRR@25 / +0.0004 headline.
7. Adding the model to the ordering itself makes it worse (+0.0187 → +0.0041 warm, +0.0047 → +0.0007 cold),
   and the fully fused list re-sorted by the fusion is −0.0285 warm / −0.0085 cold.
8. Option B as stated is −0.190 warm / −0.056 cold; its positive form promotes rank 1 and spends `lock1`.
9. Popularity as the second signal is negative in both regimes (−0.0237 warm, −0.0254 cold).
10. Both forms are a third of the +0.015 bar, cold CIs on zero: ship nothing, or ship the free ten lines.
