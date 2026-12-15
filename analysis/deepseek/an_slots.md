# AN-SLOTS — dynamic analogue-slot allocation

**Verdict: NO-GO.** The shipped fixed 5-slot merge at output ranks 2,4,6,8,10 stays. No notebook patch is
built. Rank-1 allocation is not a tuning question that a better gate can rescue: it loses on both instruments,
and the loss is large enough (−0.30 MRR in the best rank-1 variant, −0.40 in the two-slot-at-the-top variant)
that no plausible confidence signal closes it. Fewer-slots-when-weak is worth ≤ +0.0006 MRR on the cost side
and −0.012 mrr5 on the benefit side, i.e. noise with the wrong sign on the side that matters.

The one-line reason: **a slot at rank 1 is worth at most `max(p_base, p_channel)`, and the analogue channel's
top-1 precision (0.326 best-case, 0.34 typical, 0.12 cold) is below the base's rank-1 precision on the board
(0.440) in every measurement I can make.** Accounting for the cell's dedupe the bar is higher still (0.59). The
break-even is a single comparison, and the channel is on the wrong side of it everywhere.

---

## 1. The decision is one comparison

Rank-1 allocation is not about "how many slots". Whichever structure sits at rank 1 contributes 1.0; the other
one moves down one. So the rank-1 swap is worth

```
ΔMRR(rank-1 swap) = p_channel − p_base        (p = P(the structure at rank 1 is the truth))
```

and the only way a dynamic rule helps is if it hands rank 1 to the channel on a *subset* where `p_channel >
p_base`. Everything below is a measurement of the two precisions, on the same molecules wherever possible.

| quantity | value | where it comes from |
|---|---|---|
| board base rank-1 precision `p_base` | **0.440** | `strongbase.md` §4, hidden board post-cell |
| board truth present in the 25-list | 0.612 (0.440 at rank 1, 0.172 in 2-25, worth 0.041 MRR) | same |
| board absent mass | 0.388 | same |
| channel top-1 precision, warm, deployed choices | **0.340** | `analog_deployed_w4.json`, 100 held-out |
| channel top-1 precision, cold / colder | **0.120 / 0.050** | `an_cold_enveda.json`, `an_cold2.json` |
| channel top-1 precision on the SIM+tier bench (same molecules as the real final list) | **0.326** | new, §3 — and this is the *favourable* case |
| base rank-1 precision on the SIM+tier bench | 0.567 | new, §3 — the board's base is weaker (0.440) |

The exact break-even, with the cell's dedupe taken into account, is not `p_base` but **0.59**: a rank-1 slot
costs 0.5 on the 44 % of the board where the base is right at rank 1 (plus ~0.01 on the 17 % at ranks 2-25) and
can only pay on the 38.8 % that is absent, because wherever the truth is already somewhere in the base list the
dedupe removes the channel's copy and the slot can only displace. So the channel needs
`q_absent > 0.228 / 0.388 = 0.59`. Measured: **0.34**.

I lead with the more lenient reading anyway — `max(p_base, p_channel) = 0.44` — because it is the most generous
bar this decision can be given, and the channel fails that one too. Against 0.44 it needs +0.10 more top-1
precision; against the dedupe-aware 0.59 it needs +0.25. Neither is a gate-tuning gap.

---

## 2. Two instruments, one side of the ledger each

No single leak-free bench has both a board-like final list *and* the analogue tier, so each instrument is used
for what it can actually see. Both are stated with their bias, and the two biases point in opposite directions
— which is why the disagreement is informative rather than confusing.

| | instrument A — analogue bench | instrument B — SIM + PubChem tier (new) |
|---|---|---|
| population | 100 held-out timsTOF class-3 truths | 307 v66-SIM molecules with ≥1 analogue anchor |
| has the real final-25 list | **no** (base = `rank_model`, top-1 0.020) | **yes** (`rank_rows.final_rank`, shipped order) |
| has the tier / analogue vote | yes (deployed choices) | yes (same cell functions, warm library) |
| can measure | **benefit** (rescuing absent truths) | **cost** (displacing truths already in the list) |
| cannot measure | displacement of a good base (there isn't one) | rescues (the truth is already in the list, so an inserted candidate is rarely it) |
| bias | over-states benefit (base 2 % right vs board 44 %) | over-states cost (base 57 % right vs board 44 %) |

Instrument A's numbers (`mrr5` = mean of `1/p_j` over the truth's analogue rank `j`, contribution 0 if `j` is
deeper than the slots; "gain" = `0.4·796/897·mrr5`, the `analog.md` convention, which this table reproduces to
the digit: 0.35496 × 0.21842 = 0.07753):

| rule | ranks used | warm mrr5 | warm gain | cold mrr5 | cold gain | colder mrr5 | colder gain |
|---|---|---|---|---|---|---|---|
| none | — | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 slot | 2 | 0.1700 | 0.0603 | 0.0600 | 0.0213 | 0.0250 | 0.0089 |
| 2 slots | 2,4 | 0.2050 | 0.0728 | 0.0750 | 0.0266 | 0.0250 | 0.0089 |
| 3 slots | 2,4,6 | 0.2067 | 0.0734 | 0.0783 | 0.0278 | 0.0250 | 0.0089 |
| 4 slots | 2,4,6,8 | 0.2154 | 0.0765 | 0.0796 | 0.0282 | 0.0250 | 0.0089 |
| **5 (shipped)** | 2,4,6,8,10 | **0.2184** | **0.0775** | **0.0796** | **0.0283** | **0.0250** | **0.0089** |
| 7 slots | 2,4,6,8,10,12,14 | 0.2201 | 0.0781 | 0.0827 | 0.0294 | 0.0266 | 0.0094 |
| rank-1, spread | 1,3,5,7,9 | 0.4020 | 0.1427 | 0.1454 | 0.0516 | 0.0500 | 0.0178 |
| rank-1, top-heavy | 1,2,4,6,8 | 0.4279 | 0.1519 | 0.1567 | 0.0556 | 0.0500 | 0.0178 |
| rank-1, contiguous | 1,2,3,4,5 | 0.4368 | 0.1551 | 0.1592 | 0.0565 | 0.0500 | 0.0178 |

Paired bootstrap, 4,000 resamples, vs the shipped 5-slot rule (Δmrr5):

| rule | warm | cold | colder |
|---|---|---|---|
| rank-1 1,3,5,7,9 | +0.1836 [+0.1411,+0.2293] | +0.0659 [+0.0360,+0.0995] | +0.0250 [+0.0050,+0.0500] |
| rank-1 1,2,4,6,8 | +0.2095 [+0.1668,+0.2543] | +0.0771 [+0.0458,+0.1125] | +0.0250 [+0.0050,+0.0500] |
| 3 slots | −0.0118 [−0.0190,−0.0055] | −0.0013 [−0.0038,+0.0000] | 0.0000 |
| 2 slots | −0.0134 [−0.0212,−0.0067] | −0.0046 [−0.0104,+0.0000] | 0.0000 |
| 7 slots | +0.0017 [+0.0000,+0.0042] | +0.0031 [+0.0007,+0.0064] | +0.0016 [+0.0000,+0.0039] |

**These rank-1 wins are an artefact of the bench's base being 2 % right.** The 2×2 on the same 100 warm
molecules: `base_rank1 = 2`, `analogue_top1 = 34`, `both = 1`. With the base right twice in a hundred, inserting
at rank 1 destroys almost nothing and the rule looks like a +0.21 mrr5 free lunch. That is the entire mechanism,
and it is why the instrument cannot adjudicate this decision on its own.

---

## 3. Instrument B — SIM + PubChem tier, same molecules, both lists

Built as specified: the v66 SIM molecules whose truth and query spectrum both exist locally, the notebook's own
analogue path (cell 17 `build_spectra`/`load_library`/`library_raw_edges`, deployed choices, 5 anchors), scored
as `Σ_j modcos_j⁴ · Tanimoto(cand, anchor_j)` over the PubChem structures inside ±10 ppm of the neutralised
precursor, deduped by stereo-stripped canonical SMILES, excluding everything already in the base list. The
query's own compound is excluded from the anchors by the **competition metric key** (`metric_identity` =
InChIKey-14, `analysis/formulainj/_frozen/cells/f47.py`), so the channel never sees the answer.

Coverage: 348 SIM molecules have both a truth and a query spectrum; **307** produce ≥1 anchor and are scored
(the other 41 fire nothing and are untouched by any slot rule). Tier truth found for 297/307 (97 %), at top-1
**0.326**, top-5 0.612, top-25 0.811. The tier is dense (`n_cand` median 8,851 structures per query) and the
channel always has 5 non-base candidates (`n_new = 5` on every row), so slot count is a free choice here, not a
data limit.

The real shipped 5-list, rebased to the frozen metric key (Δ vs the shipped order, MRR@25 = the competition
metric on these 307 molecules, paired bootstrap):

| rule | MRR@25 | rank-1 fixes | rank-1 breaks | Δ vs shipped [95 % CI] |
|---|---|---|---|---|
| no insert | 0.7534 | — | — | +0.0614 |
| 1 slot (2) | 0.6979 | 0 | 0 | +0.0059 [+0.0041,+0.0077] |
| 2 slots (2,4) | 0.6929 | 0 | 0 | +0.0009 [+0.0004,+0.0015] |
| 3 slots (2,4,6) | 0.6924 | 0 | 0 | +0.0004 [+0.0001,+0.0006] |
| **5 slots (shipped)** | **0.6920** | **0** | **0** | — |
| 7 slots | 0.6920 | 0 | 0 | 0.0000 |
| rank-1 (1,3,5,7,9) | 0.3951 | **5** | **171** | **−0.2969 [−0.3237,−0.2709]** |
| rank-1 (1,2,4,6,8) | 0.2887 | **5** | **171** | **−0.4033 [−0.4372,−0.3700]** |
| rank-1 (1,2,3,4,5) | 0.1821 | **5** | **171** | −0.5099 [−0.5508,−0.4700] |

Read the cost mechanism off the distribution — base truth rank on these 307: 174 / 92 / 28 / 4 / … at ranks
1 / 2 / 3 / 4 / …, and 1 where the truth is outside the 25-list. The shipped merge's whole cost is the **92
truths at base rank 2 pushed to rank 3** (0.5 → 0.333, −0.167 each), plus a thin tail: −0.0614 total. A rank-1
rule instead demotes **171 of the 174 rank-1 truths**, which is where −0.30 comes from.

The 5 "fixes" are real but tiny and are *not* the mechanism the task was hoping for: in those 5 the inserted
candidate is metric-identical to the truth (same InChIKey-14) while being a different structure under the
cell's dedupe key (stereo-stripped canonical SMILES), so it survives the dedupe and promotes the truth from
rank 2–3 to 1. Five promotions against 171 demotions.

### Head-to-head on the same molecule

| | count | P(base rank-1 correct) | P(tier top-1 correct) |
|---|---|---|---|
| all 307 | | 0.567 | 0.326 |
| both correct | 68 | | |
| base only | 106 | | |
| tier only | 32 | | |
| neither | 101 | | |
| **disagreement slice (n=138)** | 106 vs 32 | **0.768** | **0.232** |

When the two channels disagree about rank 1 — the only case where the slot choice matters — **the base is right
three times as often as the analogue vote**, on a bench where both see the same molecules and the channel is
given its best-possible conditions (the query's own spectrum is in the library, so its anchors are unusually
close: top-1 modcos median 0.845 vs 0.524 on the bench). On the board the base is weaker (0.440), so this
3.3:1 ratio will narrow, but it starts from the channel's *optimistic* precision and still needs the base to
fall by a third before the ratio reaches 1.

---

## 4. Can a confidence gate find the rank-1 cases? No.

Every gate I can build from runtime observables, applied to instrument B (gate fires → rank-1 rule 1,2,4,6,8,
else shipped). Not one slice is non-negative:

| gate | fires | n | MRR@25 | Δ vs shipped |
|---|---|---|---|---|
| none | 1.00 | 307 | 0.2887 | −0.4033 [−0.4372,−0.3700] |
| cos ≥ 0.90 | 0.29 | 89 | 0.5727 | −0.1193 [−0.1464,−0.0943] |
| anchor agreement ≥ 3 | 0.20 | 61 | 0.6127 | −0.0793 [−0.1037,−0.0576] |
| cos ≥ 0.90 & agreement ≥ 3 | 0.08 | 25 | 0.6538 | −0.0382 [−0.0547,−0.0227] |
| tier score gap ≥ 50 % of top-1 | 0.02 | 7 | 0.6768 | −0.0152 [−0.0282,−0.0065] |

Every slice is negative. The precision table shows why, and it is subtler than "the channel is always worse":

| slice | n | P(base rank-1) | P(tier top-1) | P(both) |
|---|---|---|---|---|
| all | 307 | 0.567 | 0.326 | 0.221 |
| top-1 modcos ≥ 0.65 | 293 | 0.570 | 0.331 | 0.225 |
| top-1 modcos ≥ 0.80 | 203 | 0.562 | 0.365 | 0.251 |
| top-1 modcos ≥ 0.90 | 89 | 0.539 | 0.416 | 0.281 |
| anchor agreement ≥ 3 | 61 | **0.590** | **0.738** | 0.525 |
| anchor agreement = 5 | 18 | **0.833** | **0.889** | 0.722 |
| tier top-1/top-2 gap ≥ 50 % | 7 | 1.000 | 0.857 | 0.857 |

Two slices do put the channel ahead — anchor agreement ≥ 3 (0.738 vs 0.590) and = 5 (0.889 vs 0.833) — and that
is precisely why the gate cannot be used: **the slice where the channel is more precise is the slice where it is
saying the same thing as the base.** 52–72 % of those rows have both correct, so the candidate is metric-equal to
a structure already in the base; and because on this instrument the truth is in the base list on 306 of 307
rows, the cell's dedupe removes the channel's copy in the other rows too, and the slot goes to the next candidate. The edge
(0.738 − 0.525 = 0.213 rows where the channel's top-1 is the truth and the base's is not) is structurally
uncollectable here, and what remains is 61 rows displacing a base that is right 59–83 % of the time. That is the
−0.079. Meanwhile the slices where the channel *could* add something new are the ones where it is less precise
than the base (0.416 vs 0.539 at cos ≥ 0.9; 0.857 vs 1.000 at gap ≥ 50 %), and the cosine gates fire on 95 % of
queries at ≥ 0.65 — a gate that fires everywhere is not a gate.

The analogue bench shows the same shape from the other side: cos ≥ 0.65 raises *its* top-1 precision to 0.567 on
30 molecules, but that bench's base is right 2 % of the time, so the same slice cannot tell us whether it would
beat a 0.44 base — and on instrument B, where it can, it does not.

---

## 5. Fewer slots when weak / more slots when confident

Both directions are measurable and both are rounding errors.

- **Fewer.** On instrument B, trimming 5→3 *saves* +0.0004 MRR [+0.0001,+0.0006] and 5→2 saves +0.0009;
  on instrument A trimming 5→3 *costs* −0.0118 mrr5 warm [−0.0190,−0.0055] and −0.0013 cold. The two
  sides nearly cancel, and the sign flips depending on which instrument you believe.
- **Gated fewer.** "Trim only when weak" is worse, because the weak cases are exactly the ones where the deep
  slots are the last chance at a hit: at `cos ≥ 0.90` on instrument B the trim is exactly 0.0000 (all fired rows
  are strong), and on instrument A the low-cosine rows still carry rank-1 precision 0.343 (≤ 0.5 bucket).
- **More.** 5→7 buys +0.0017 warm / +0.0031 cold mrr5 and is *literally a no-op* on instrument B (identical
  MRR), because the cell caps the channel at 5 candidates — the 6th and 7th slots only exist if that cap is
  raised, which is a different change than re-ordering. It is the only direction with a consistent (if
  microscopic) sign at the cap unchanged, and +0.0017 mrr5 is +0.0006 in headline units — below the noise floor
  of the instrument that would have to confirm it.

Slot *count* is not the lever. The shipped 5 is at the flat part of the curve on both instruments, which is
also why the shipped notebook was hard to beat in the first place.

---

## 6. Cold

Cold is measured through `an_cold.md`'s own scenarios (no `enveda-180`; and additionally no `pluskal_ms2`),
re-scored here on the same `1/p_j` model as the warm table so the comparison is apples to apples:

| scenario | queries with ≥1 anchor | arm mrr5, shipped | arm mrr5, rank-1 | Δmrr5 rank-1 vs shipped |
|---|---|---|---|---|
| warm (full train) | 89/100 | 0.2184 | 0.4279 | +0.2095 [+0.1668,+0.2543] |
| cold: no `enveda-180` | 68/100 | 0.0796 | 0.1567 | +0.0771 [+0.0458,+0.1125] |
| colder: no `enveda-180` + no `pluskal_ms2` | 50/100 | 0.0250 | 0.0500 | +0.0250 [+0.0050,+0.0500] |

The channel's rank-1 hits on instrument A are **34 / 12 / 5 of 100** (warm / cold / colder) — every one of them
is a "fix" with no base to break, because that bench's base is wrong 98 % of the time. Instrument B is where the
breaks live: 5 fixes against 171 breaks per 307.

The *sign* of the bench's rank-1 answer survives cold (it must — the bench's base is 2 % right whether the
library is warm or cold), but the channel's precision falls with it: **0.34 → 0.12 → 0.05** at rank 1. Since the
break-even is a precision comparison against a base that does not weaken, cold makes the NO-GO strictly
stronger: the channel's already-insufficient 0.34 becomes 0.12. `an_cold.md`'s conclusion — the gain shrinks
but stays positive — is about the *5-slot* channel. It does not extend to rank 1.

Convention note: `an_cold.md` reports arm mrr5 0.2591 / 0.0966 / 0.0535 under its own model. On the model used
here (which reproduces `analog.md`'s warm +0.0775 exactly) the same arms are 0.2184 / 0.0796 / 0.0250. The
cold/warm ratio is 0.36 under both (0.373 vs 0.364), so nothing in the cold conclusion depends on the choice.

Cold on instrument B (a cold-library SIM rebuild) was not run: the verdict is already decided by the precision
comparison, the cold bench measures the same quantity on the harder side, and a rebuild costs ~11 min per
library for a number that can only widen the margin.

---

## 7. What would change the answer

1. **A leak-free measurement of `q_absent ≥ 0.59`** — i.e. the channel's top-1 precision *on molecules whose
   truth is absent from the base list*, which is the only place a rank-1 slot can pay. Nothing I have reaches
   0.34, and the SIM cannot measure it at all (its truth is always present, so the dedupe deletes the evidence).
   This is a property of the channel, not of the allocation rule.
2. **A base-confidence signal with real separation.** The fusion's own top-1/top-2 score gap is nearly
   degenerate on these molecules (median 9 % of top-1; only 7/307 above 50 %), so "the base is unsure here" is
   not observable today. If a future fusion exposes a calibrated uncertainty, the rank-1 decision becomes
   `p_channel(slice) > p_base(slice)` and could be revisited per slice.
3. **The redundancy gate** — skip the insert when the analogue top-1 is already in the base list. It looks free
   on instrument B (the base already has the truth, so the insert is pure displacement) and that is exactly
   why instrument B cannot evaluate it: the slice where it fires is the slice where the truth is *not* absent,
   i.e. the slice where the channel has nothing to add. Its benefit loss is unmeasurable offline. If anyone
   wants to spend a board probe, this is the cheapest remaining idea (it removes slots and never moves one up).

---

## 8. Leaks, conventions, reproduction

- **Leak-free.** The query's own compound is excluded from the analogue anchors by the competition metric key
  (`canonicalize_smiles_to_ik14`, InChIKey-14, stereo-stripped and tautomer-canonicalised — the frozen
  definition in `analysis/formulainj/_frozen/cells/f47.py`), and candidates already in the base list are
  excluded by stereo-stripped canonical SMILES, as the deployed cell does. No Kaggle call, no web, no
  submission, no push; everything written under `analysis/deepseek/`.
- **Metric key.** The SIM's own `is_truth` flag and the frozen InChIKey-14 key agree on every one of the 307
  rows (the position crosstab is diagonal), so the choice of key does not move any number here. All slot
  arithmetic uses the frozen key.
- **What is not measurable here.** The board itself (no submission allowed); the timsTOF stratum; whether the
  hidden `test.parquet` rows exist in `train.parquet` (if they do, the channel is a lookup and its precision is
  higher than 0.34 — `analog.md` §limits); the displacement cost of a base as weak as the board's (instrument A
  has no good base, instrument B's is stronger than the board's).
- **Reproduce.**
  - `py -3.14 -X utf8 analysis/deepseek/an_slots_build.py --scen warm --out an_slots_nb_warm.parquet`
    (671 s: library load 349 s, 12,369 raw edges)
  - `py -3.14 -X utf8 analysis/deepseek/an_slots_score.py --workers 6 --out an_slots_score_warm.json` (311 s)
  - `py -3.14 -X utf8 analysis/deepseek/an_slots_bench.py` → `work/an_slots_bench.txt` (slot tables, §2)
  - `py -3.14 -X utf8 analysis/deepseek/an_slots_runbench.py` / `an_slots_runsim.py` (drivers for
    `an_slots_gate.py`) → `work/an_slots_gate_bench.txt`, `work/an_slots_gate_sim.txt`
  - raw: `work/an_slots_bench.txt`, `work/an_slots_gate_bench.txt`, `work/an_slots_gate_sim.txt`,
    `work/an_slots_score_warm.log`, `work/an_slots_score_warm.json`, `work/an_slots_nb_warm.parquet`

**Bottom line for the next task:** the analogue channel's value is real but it lives in ranks 2-10, where a
wrong candidate costs little. Moving it up is a bet that it out-precises the base, and on every measurement I
can make it does not — 0.33 against 0.44, with cold making it worse. Keep the merge; do not spend a slot on it.
