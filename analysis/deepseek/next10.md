# next10 — ten one-change tests on the 0.514 base, ranked

Base: `kaggle/p514-kz/casmi26-p514-kz.ipynb`, cell 29 (the ICEBERG+GLACIER fusion cell; last code cell,
reproduced as `work/next10/c25.py`). Bench: the MSG-free isomer bench (`work/lamleak/bench.json`, 1,387 molecules,
25-candidate lists), same paired bootstrap and the same three gates as `lam_leak.md`.

**Verdict.**

1. **The rank prior — `_base_scores = 1/(i+1)` — is the only lever left inside the fusion cell that pays, and it pays
   more than the queued lambda changes on this bench: `1/(i+2)` gives +0.0098 MRR on the 394 clean truths and +0.0127
   on the 541 NOT_TRAIN truths, both CIs excluding zero, 10:2 and 16:2 fix:break.** It is one arithmetic character,
   uses no new model, no new input and no new runtime.
2. **Four of the ten pass the pre-registered gates**: the prior flatten `1/(i+2)` (GO), the equivalent `1/((i+1)**0.5)`
   (GO, same bet, do not ship both), the ICE weight `[0.65, 0.5]` (GO, orthogonal to the queued `[0.5, 0.85]` /
   `[0.5, 1.0]`), and the conservative `1/((i+1)**0.75)` (weak GO).
3. **Six fail, and three of those are informative rather than null**: protecting rank 1 costs −0.008 not-train
   (the gain *is* the rank-1 isomer swap), `top_n=20` loses the last five slots at zero not-train value, and
   single-model fusion (ICE only or GL only) loses ≈0.013–0.019, i.e. the two models are complementary.

---

## 0. Already queued — not re-proposed

`NLC`, `NLC → [0.5, 0.85]`, `[0.5, 0.85]`, `[0.5, 1.0]`, `vt2`. Nothing below touches those five, and nothing below
is a restatement of them: the overlap test (§3) puts the closest pair (prior flatten vs `[0.5, 0.85]`) at
r = 0.53 on per-molecule MRR.

## 1. What this bench can and cannot decide

- **Leak status, every table.** `CLEAN` (n = 394, 305 rankable) = the truth structure is in MassSpecGym **nowhere**;
  `NOT_TRAIN` (n = 541, 439 rankable) = not in the MSG **train** fold. Bench identity reproduces exactly:
  popularity prior 0.4017, kz 0.4292 (clean) / 0.5075 (not-train).
- **Gates** (fixed in `lamleak_run2.py`, reused unchanged): (1) primary on NOT_TRAIN — 95 % paired-bootstrap CI lower
  bound > 0 **and** fix:break ≥ 2; (2) clean confirmation — CI lower ≥ −0.001 and ratio ≥ 2; (3) mechanism — the
  increment over the row below must be positive off-train.
- **The board metric is MRR-like** (`HANDOFF.md` L102: shuffled lists score 0.092 with recall@25 ≈ 0.60 and
  "MRR on found ≈ 0.79"), so bench MRR is the right proxy. But bench→board shrinkage has been large: NLC was
  +0.0137 bench clean and its board expectation was ≤ +0.004. Treat `+0.010` here as "worth a slot", not as
  "+0.010 on the board".
- **timsTOF stratum: not available for this bench.** `bench.json` carries no `instrument_type` column (its truths are
  GNPS/MSG structures, not the hidden test's timsTOF molecules), so no timsTOF split can be reported here. That is a
  real caveat, not an omission: the hidden test is 100 % timsTOF, and `big_class3.md` records that the instrument/
  inference mismatch is where GLACIER's isomer discrimination is least proven. Any fusion-side gain below is a proxy
  for a timsTOF-negative target.
- The bench base is the **popularity prior**, so re-sort gains overstate board value (the real lists are already
  fused); fix:break and the two populations are the honest signals.

## 2. The ranked ten

All numbers are dMRR versus kz (`[0.5, 0.5]`, `1/(i+1)`, `top_n=25`, `min_covered=2`), paired bootstrap 10,000×,
seed 11. `Δtop1` is the same comparison on rank-1 hit rate, because that is the metric the queue is judged on.

| # | test (one change) | clean n=394 | fix:brk | NOT_TRAIN n=541 | fix:brk | Δtop1 clean / not-train | verdict |
|---|---|---|---|---|---|---|---|
| 1 | prior `1/(i+1)` → `1/(i+2)` | **+0.0098** [+0.0011,+0.0190] | 10:2 | **+0.0127** [+0.0050,+0.0208] | 16:2 | +0.0203 / +0.0259 | **GO** |
| 2 | prior → `1/((i+1)**0.5)` | **+0.0094** [+0.0016,+0.0181] | 9:1 | **+0.0123** [+0.0052,+0.0201] | 15:1 | +0.0203 / +0.0259 | **GO** (same bet as 1) |
| 3 | ICE weight `0.5` → `0.65` | **+0.0044** [−0.0002,+0.0099] | 3:0 | **+0.0056** [+0.0006,+0.0110] | 6:1 | +0.0076 / +0.0092 | **GO** |
| 4 | prior → `1/((i+1)**0.75)` | +0.0026 [−0.0006,+0.0068] | 2:0 | +0.0036 [+0.0002,+0.0077] | 4:0 | +0.0051 / +0.0074 | **GO** (weak) |
| 5 | prior → `1/(i+4)` | +0.0103 [−0.0028,+0.0237] | 17:8 | +0.0139 [+0.0026,+0.0256] | 27:11 | — | NO-GO, gate 2 |
| 6 | prior → `1/(i+5)` | +0.0131 [−0.0013,+0.0276] | 19:9 | +0.0181 [+0.0057,+0.0307] | 31:12 | — | NO-GO, gate 2 by 0.0003 |
| 7 | ICE weight → `0.80` | +0.0050 [−0.0038,+0.0141] | 7:4 | +0.0082 [+0.0001,+0.0168] | 13:6 | — | NO-GO, gate 2 |
| 8 | ICE weight → `0.60` | +0.0035 [−0.0002,+0.0081] | 2:0 | +0.0041 [−0.0002,+0.0087] | 4:1 | — | NO-GO, gate 1 by 0.0002 |
| 9 | `top_n` `25` → `20` | +0.0043 [+0.0008,+0.0084] | 1:0 | +0.0001 [−0.0052,+0.0045] | 1:1 | — | NO-GO, gate 1 |
| 10 | keep the incoming leader | −0.0038 [−0.0102,+0.0013] | 1:4 | −0.0083 [−0.0148,−0.0028] | 1:10 | — | NO-GO (negative) |

Only **three distinct ideas** are in that slate, and that is the finding: after the lambda and NLC queues, the fusion
cell has three live degrees of freedom left — the shape of the rank prior, the ICE:GL split, and the reach/guards.
The sweeps above are the boundary of each idea, not ten independent bets.

### 2.1 #1 — `1.0 / (i + 2)` (recommended)

old (cell 29, unique):

```python
_base_scores = [1.0 / (i + 1) for i in range(len(_top25))]
```

new:

```python
_base_scores = [1.0 / (i + 2) for i in range(len(_top25))]
```

Clean +0.0098 (CI +0.0011…+0.0190), 10 rank-1 fixes / 2 breaks; not-train +0.0127 (+0.0050…+0.0208), 16/2.
Rank-1 hit rate 116 → 124 clean, 203 → 217 not-train, both CIs excluding zero. Passes gates 1–3.

Why it works: `1/(i+1)` runs 1 → 0.042 across 25 slots. Since `rerank_multi` z-scores the base *inside* each
same-formula group (mean group size ≈ 23 on this bench), that prior owns most of the fused z-range and the models can
only move a member when their joint z-gap beats it. Flattening the prior compresses its z-range, so the *same*
ICE/GL evidence is allowed to act where it previously could not: kz already reorders 367/394 clean molecules against
the input list, and `1/(i+2)` overturns the kz order in **352** of them. The mechanism is not "more churn", it is
churn in the direction the two scorers point, at a fix:break of 10:2 (clean) and 16:2 (not-train).

Cost: none. Same `rerank_multi` call, same inputs, same runtime, no new files; the cell's candidate-set and round-trip
assertions are untouched. CPU/VT risk from `cpu_risk.md` is unchanged.

### 2.2 #2 — `1.0 / ((i + 1) ** 0.5)`

old: as above. new:

```python
_base_scores = [1.0 / ((i + 1) ** 0.5) for i in range(len(_top25))]
```

Clean +0.0094 (+0.0016…+0.0181), 9/1; not-train +0.0123 (+0.0052…+0.0201), 15/1. Identical rank-1 outcome
(124 / 217) and per-molecule correlation 0.90 clean / 0.93 not-train with #1: **it is the same bet.** It is listed
because a power exponent is the smoother way to express it; ship one, not two. If both are run as separate board
tests they will return the same answer twice.

### 2.3 #3 — ICE weight `[0.65, 0.5]`

old (cell 29, unique):

```python
                                               [0.5, 0.5], top_n=25, min_covered=2)
```

new:

```python
                                               [0.65, 0.5], top_n=25, min_covered=2)
```

Clean +0.0044 (−0.0002…+0.0099), 3/0; not-train +0.0056 (+0.0006…+0.0110), 6/1; rank-1 +0.0076 / +0.0092.
The queued work raises the **GLACIER** weight; this raises **ICEBERG** and leaves GL at 0.5. Correlation with
`[0.5, 0.85]` is only 0.30 clean / 0.38 not-train and the rank-1 flip sets share 0.22 (Jaccard) — a different set of
molecules, so it is worth a slot even if the queue lands. The curve is shallow and turns over:
0.50 → +0.0000, 0.55 → +0.0014, 0.60 → +0.0035, **0.65 → +0.0044**, 0.70 → +0.0028, 0.80 → +0.0050 with a widening
CI and 6 breaks. 0.65 is the only point on the curve that clears both gates.

### 2.4 #4 — `1.0 / ((i + 1) ** 0.75)`

new:

```python
_base_scores = [1.0 / ((i + 1) ** 0.75) for i in range(len(_top25))]
```

Clean +0.0026 (−0.0006…+0.0068), 2/0; not-train +0.0036 (+0.0002…+0.0077), 4/0. A weak GO: it is the conservative
member of the family in §2.1–2.2, with only 2 clean flips and a clean CI that still touches zero. It exists so the
family has a low-risk rung; nothing recommends it over #1.

### 2.5 The failing rungs, and why they are the boundary

`1/(i+4)` and `1/(i+5)` give the **largest clean point estimates of anything measured here** (+0.0103, +0.0131) and
are unambiguous on not-train (+0.0139, +0.0181, CIs excluding zero), but their clean CIs reach −0.0028 / −0.0013 and
their break counts climb to 9–12. Gate 2 bites. On the better-powered population the prior improves monotonically out
to `1/(i+5)` (not-train MRR 0.5075 → 0.5202 → 0.5207 → 0.5214 → 0.5256 for `i+2, i+3, i+4, i+5`), while the clean
point estimate is noisy (0.0098, 0.0080, 0.0103, 0.0131) and the break count rises with it. That is a sample-size
statement, not a refutation: `1/(i+4)` is the aggressive version if a second prior slot is ever wanted, but it fails
the rule we fixed before looking, so it is NO-GO here.

### 2.6 The two guards (both NO-GO, exact strings kept for the record)

Reordering is confined to the first 20 slots (#9):

old (cell 29, unique): `top_n=25, min_covered=2)` → new: `top_n=20, min_covered=2)`

Protecting the incoming leader (#10):

old (cell 29, unique):

```python
_reordered = [_top25[i] for i in _order]
```

new:

```python
_reordered = [_top25[i] for i in _order]
                if _reordered[0] != _top25[0]:                      # keep the incoming leader
                    _j = _reordered.index(_top25[0])
                    _reordered[0], _reordered[_j] = _reordered[_j], _reordered[0]
```

Both lose: −0.0038 / −0.0083 for the leader guard, +0.0043 / +0.0001 for `top_n=20`. Read together they say the
fusion's value is concentrated in ranks 2–20 and in the rank-1 isomer swap specifically — every guard that removes
either one costs money.

## 3. Overlap — do not spend two slots on one bet

Per-molecule dMRR correlation on clean / not-train:

| | `[0.5,0.85]` | `[0.5,1.0]` | `[0.65,0.5]` | `1/(i+2)` | `1/((i+1)**0.75)` |
|---|---|---|---|---|---|
| `[0.5,0.85]` | 1 | 0.80 / 0.82 | 0.30 / 0.38 | 0.54 / 0.53 | 0.38 / 0.31 |
| `[0.65,0.5]` | 0.30 / 0.38 | 0.24 / 0.37 | 1 | 0.41 / 0.43 | 0.68 / 0.66 |
| `1/(i+2)` | 0.54 / 0.53 | 0.48 / 0.51 | 0.41 / 0.43 | 1 | 0.43 / 0.48 |
| `1/((i+1)**0.5)` | 0.53 / 0.54 | 0.50 / 0.52 | 0.48 / 0.43 | **0.90 / 0.93** | 0.46 / 0.51 |

Three groups: {`[0.5,0.85]`, `[0.5,1.0]`} (queued), {`1/(i+2)`, `1/((i+1)**0.5)`} (#1/#2, same bet), and
`[0.65,0.5]` (#3), which is the most independent of the four and the one most likely to survive if the lambda queue
already ate the GLACIER-side gain. The natural *two-change* follow-up — not proposed here — is
`[0.65, 0.85]` on top of a passed `[0.5, 0.85]`.

## 4. Everything else measured (appendix, all vs kz, all NO-GO)

| arm | clean | NOT_TRAIN | note |
|---|---|---|---|
| `min_covered=1` | +0.0000 | +0.0000 | exactly inert: no group inside the top 25 has only one covered model |
| skip 2-member groups | +0.0000 | +0.0000 | 4 clean / 6 not-train groups are pairs, and at 0.5/0.5 a 2-member group fuses to a **tie** (+0.7071·(1−0.5−0.5)=0), so pairs already cannot move |
| `tie_eps=0` | +0.0000 | −0.0009 | the tie grid is doing its job; removing it only breaks one molecule |
| `top_n=15` | −0.0025 | −0.0047 | reordering fewer slots loses |
| `top_n=10` | −0.0058 | −0.0067 | worse still — the gain is concentrated in ranks 2–20 |
| prior `1/(i+0.5)` | +0.0003 | −0.0019 | nearly inert |
| prior `1/(i+3)` | +0.0080 | +0.0132 | clean CI −0.0041, 15:7 — fails gate 2; fills the gap between #1 and `1/(i+4)` |
| prior `1/((i+1)**1.25)` | +0.0000 | −0.0017 | sharper = fully inert; the knob is monotone in the flat direction |
| ICE only `[0.5, 0.0]` | −0.0123 | −0.0182 | dropping GLACIER loses more than any lambda change gains |
| GL only `[0.0, 0.5]` | −0.0146 | −0.0192 | likewise — the pair is complementary, not redundant |
| `[0.35, 0.5]` | −0.0030 | −0.0047 | lowering ICE hurts |
| `[0.5, 0.35]` | −0.0002 | −0.0028 | lowering GL hurts |
| `[0.5, 0.65]` | +0.0032 | +0.0045 | fails gate 1 (not-train CI −0.0007) — subsumed by the queued 0.85 |
| agree-gate (skip a group unless both models pick the same member) | −0.0156 | −0.0160 | −0.016: nearly all of the fusion's value is in groups where the models *disagree* |
| agree-gate at `[0.5,0.85]` | −0.0113 | −0.0098 | same, at the queued weight |

The agree-gate row is the sharpest thing in this appendix: the fusion only earns money on contested groups.

## 5. Considered but **not measurable on this bench** (unranked, no evidence)

These are live knobs in the notebook, but the bench carries neither the runner outputs nor the pipeline artefacts they
act on, so any number here would be invented rather than measured. Listed so they are not mistaken for untested-good.

- `ICEGL_GL_POLICY = 'H1N1'` (cell 29, line 16) → `'N1'` or `'AS355'`. Changes GLACIER's input spectra; needs a GPU
  GLACIER run. `'N1'` is exactly exp355's behaviour, so the prior is "no worse than the 0.514 base", not "+".
- `_fw_budget(1500.0)` (two sites) → 2400. Only converts into score if the runners are truncating; `cpu_risk.md`'s
  LIKELY FAIL (CPU cell 11 hard-errors long before this cell) is unaffected either way.
- `MASS_W = 0.15` (cell 0, `MASS_CENTER/-1.5, MASS_FREE 3.0, MASS_FULL 8.0`). The mass prior is live (`V8='MASS'`)
  and acts on ppm tables the bench does not hold; the 0.482-family evidence in `HANDOFF.md` is for a 0.480 base.

## 6. Caveats

1. **Leak status.** Every number above is labelled `CLEAN` (truth not in MSG at all) or `NOT_TRAIN` (not in the MSG
   train fold). Nothing in this document is an all-1,387 or MSG-train-population number; the MSG-train population is
   inflated by construction (61.0 % of bench truths are MSG-train, `lam_leak.md` §1).
2. **timsTOF.** No timsTOF split exists for this bench (no instrument column); the hidden test is all timsTOF, so the
   fusion side of these numbers is a proxy for the stratum where GLACIER is least validated.
3. **Bench base.** The base order is the popularity prior, not the deployed list, so the absolute dMRRs overstate
   board movement. The fix:break ratios and the two-population agreement are the transferable parts.
4. **One cell, one line.** None of these changes touches candidate generation, the candidate set, the submission
   format, or the assertions; each is a drop-in replacement of one line in cell 29.
5. **Ranking is by clean point estimate**; where two rows are statistically indistinguishable the tie is broken by the
   better not-train CI and the lower break count.

## 7. Files

- `analysis/deepseek/next10_bench.py` → `work/next10/bench.txt`, `bench.json` (round 1: prior exponent, `min_covered`).
- `analysis/deepseek/next10_bench2.py` → `work/next10/bench_r2.txt`, `bench_r2.json` (guards, ICE/GL split, `top_n`).
- `analysis/deepseek/next10_bench3.py` → `work/next10/bench_r3.txt`, `bench_r3.json` (prior sweep, ICE-weight curve).
- `analysis/deepseek/next10_overlap.py` → `work/next10/overlap.txt` (correlations, flip-set Jaccard, fired counts).
- `analysis/deepseek/next10_top1.py` → `work/next10/top1.txt` (Δtop-1 with paired CIs).
- `analysis/deepseek/next10_strings.py` → `work/next10/strings.txt` (each old string occurs **exactly once**, cell 29).
- `analysis/deepseek/next10_repr.py` → `work/next10/reprs.txt` (exact anchors), `next10_dump.py` → `work/next10/c*.py`.

## 8. Ten-line summary

1. Ten new one-change tests on the 0.514 fusion cell; five queued items excluded; four pass the fixed gates.
2. Rank 1: `_base_scores = 1/(i+2)` — clean **+0.0098** [+0.0011,+0.0190] 10:2, NOT_TRAIN **+0.0127**
   [+0.0050,+0.0208] 16:2, Δtop-1 +0.0203 / +0.0259. Zero cost, one line.
3. Rank 2: `1/((i+1)**0.5)` — clean +0.0094, not-train +0.0123; correlation 0.90/0.93 with rank 1, i.e. the same bet.
4. Rank 3: ICE weight `[0.65, 0.5]` — clean +0.0044, not-train +0.0056, only 0.30/0.38 correlated with the queued
   GLACIER raise, so it survives the queue.
5. Rank 4: `1/((i+1)**0.75)` — weak GO, +0.0026 / +0.0036, the low-risk rung of the same family.
6. The prior family is monotone on NOT_TRAIN out to `1/(i+5)` (+0.0181) but `1/(i+4)` and `1/(i+5)` fail the clean
   gate (−0.0028 / −0.0013); they are the boundary, not recommendations.
7. `top_n=20` (clean +0.0043, not-train +0.0001) and leader protection (not-train −0.0083) both fail: the gain lives
   in ranks 2–20 and *specifically* in rank-1 isomer swaps.
8. Single-model fusion loses 0.012–0.019; the agree-gate loses 0.016 — ICE and GLACIER are complementary and only
   earn on the groups they contest.
9. `min_covered=1` and 2-member-group handling are exactly inert (2-member groups tie at 0.5/0.5 by construction).
10. Every number above is CLEAN (394) or NOT_TRAIN (541) with its leak status stated; the bench has no timsTOF split,
    and bench→board shrinkage (NLC: +0.0137 → ≤+0.004) means these are test-worthy, not board-sized.
