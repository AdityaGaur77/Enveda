# AN-GOLD — where the last 0.011 points live (0.524 -> gold 0.535)

## Verdict

**NO-GO for a bucket-C patch.** On the leak-free judge the recoverable MRR *is* bucket C (truth shipped at rank
2-25): 137/234 molecules, **95.5 %** of the judged loss, and within it the one deployable signal — "the incumbent
rank-1 scorer's rank-1 sits at shipped rank 2" — is real and large offline (**+0.0876 MRR, 95 % CI +0.0556 …
+0.1197**, 53 wins / 12 losses, stable on both md5 halves). But every public board arm that already spends this
exact lever is worth only **+0.000 … +0.004**: the same 1/rank arithmetic, a 1–3 % transfer. After that rule **82 %
of the judged loss remains**, 58 points of it in 75 molecules where engine-1 has no rank-1 rescue, and the 4
molecules that fall out of the top 25 are a subset of the 22 "hurt" molecules `an_gate` already failed to gate.
The public 0.524 notebook has already taken the late-rerank money. The last 0.011 is a better **isomer model** (or
absent-truth recall), not a rerank rule; on ~125 public molecules it is about **3 rank-2→1 flips**.

## Defaults rejected

The three approaches most people would try first, written before any bench number was computed:

1. **Sweep every gate/threshold/signal on the 234-molecule judge and ship the best arm.** Rejected: 22 molecules
   hurt out of 234, and `an_gate` already ran exactly that sweep (5 signals × 3 thresholds × 2 directions + 4
   binary = 34 arms) with **zero positive arms on the frozen test half**. Instead: four rules frozen by
   construction (no threshold search), all reported with CIs, plus a cascade that measures their overlap.
2. **Copy the newest public notebook / blend the 0.524 "weak-group STRAT" with something else.** Rejected: the
   78-arms ledger says the board moved by copying new notebooks (+0.001–0.006) and 91 teams sit on 0.521; the task
   is to find what the public line does *not* do. A blend of public arms is a bet on the private 400 being like
   the public 125, which is exactly what the tie at 0.521 falsifies.
3. **Blame the 38.8 % absent truths and build a generator / pool / library expansion.** Rejected: `an_gen`,
   `an_pool`, `an_origin`, `an_delta`, `an_xadd`, `an_self/2` have already measured that channel NO-GO, and the
   judge cannot see absent truths at all (it is a present-truth instrument). Instead: measure what the judge can
   price, and state the absent share as out of scope rather than re-deriving it.

Checks on what I did use. **(a) Judge:** could not be dropped into another project — it is the only sim whose
ranker and spectrum models held out the bench identities (`an_xaudit` §3), and the 18k r1bench cannot host a
bucket split because its lists are constructed as truth + 30 rivals (recall 100 % by construction). **(b) Bucket
definition:** not the usual "rank 1 vs not" split — it is nested on what the pipeline actually did (no row / row
but cut / shipped but not rank 1), because that is the only split that separates a generation miss from a rerank
miss. **(c) Transfer:** not the usual "offline Δ × 1" — every expectation below is anchored on a *public board
arm that already made the same change*, because the engine-1/RR8 family transfers at ~2 % (`HANDOFF`), and the
judge agrees.

---

## 1. Instrument, and what it can and cannot price

Judge: `work/out_v69-fair{0,1,2}` — 234 np molecules, engine-1 = FPNet A + `newranker_npfree`, engine-2 = fair
megayak FPNets, gated PubChem merge, RRF fusion, then the c19 ICE+GLACIER z-fusion whose output is the shipped
25 (`sub_rank`). Shipped **MRR@25 = 0.62102**, loss 0.37898, recall@25 98.3 %, rank 1 = 39.7 %.

The four lists this pipeline writes, scored as lists (`1/rank`, 0 outside 25):

| list | MRR@25 |
|---|---|
| engine-1 own list (`v_rank`) | **0.7605** |
| pre-fusion fused list (`fused_rank`) | 0.4732 |
| engine-2 own list (`e_rank`) | 0.1260 |
| shipped (`sub_rank`) | 0.6210 |

So the late fusion repairs the RRF list (+0.148) and still ends **0.14 below engine-1's own list**. That gap is
the whole of bucket C on this judge, and it is also the judge's known limit: the fair engine-2 is weak and
simulated ICEBERG covers 6/234 molecules, so the z-fusion outvotes engine-1 more often here than on the board.
The judge prices **which signal separates a right rank-1 from a wrong one**, not **what share of the board sits in
each bucket**.

Board anchors used to convert: 0.524 public = weak-group restore (`omerfarukmerey`, +0.003 on 0.521); 0.521 = the
two merged 0.521 notebooks (our `p521`); gold 0.535; one rank-2→1 flip = **+0.004** on ~125 public molecules, so
the whole gold gap is ≈ 2.75 such flips. Board MRR 0.524 with 38.8–44 % absent means present-only mean RR is
0.86–0.94 — i.e. the board's *present* population is much easier than this judge's 0.621. The judge is a stress
test of isomer discrimination, and its bucket *shares* are an upper bound on the board's.

Not priceable here: the absent bucket (0 by construction), formula-unknown queries (every truth that has a row
has its formula in the candidate set — 234/234), and library evidence (`f_lib_max = 0` for these molecules; the
fair build removes it). No library-match idea is therefore proposed, and the colder-library rule does not bind.

## 2. Bucket decomposition (task step 2)

Loss = 1 − 1/ship_rank; bucket mass = mean over all 234. CI = 10k molecule bootstrap, `rng(0)`.

| bucket | n | share | loss mass | share of judged loss | 95 % CI (mass) |
|---|---|---|---|---|---|
| A truth absent from every candidate row | 0 | 0.0 % | 0.0000 | 0.0 % | — |
| B in the rows, cut before the shipped 25 | 4 | 1.7 % | 0.0171 | **4.5 %** | 0.0043 … 0.0342 |
| C shipped in the 25, not at rank 1 | 137 | 58.5 % | 0.3619 | **95.5 %** | 0.3202 … 0.4035 |
| D rank 1 | 93 | 39.7 % | 0.0000 | 0.0 % | — |

**C is the recoverable bucket.** Its shape: **71 molecules at rank 2** (0.5 each), **34 at rank 3**, 18 at 4–5,
14 deeper. Splitting C on the one deployable signal:

| C sub-bucket | n | loss mass | share of judged loss | 95 % CI |
|---|---|---|---|---|
| rank-2 row is engine-1's rank-1 | 62 | 0.1414 | 37.3 % | 0.1109 … 0.1728 |
| no engine-1 rescue at rank 2 | 75 | 0.2205 | 58.2 % | 0.1786 … 0.2634 |

The 75 split into 43 where engine-1's own rank-1 is the (wrong) shipped rank-1 — the two engines agree and are
both wrong — and 32 where engine-1's rank-1 is elsewhere and rank 2 is something else.

Crostabs (task-specified slices). Polarity and mass come from the pipeline's own molecule constants
(`eng1_rows` `f_n_pos/f_n_neg/f_target_mass`, all 234); adduct comes from the sim test spectra, which are saved
for only 119/234 molecules (the v69 COMP test parquet was not downloaded), so 115 are "unknown":

| slice | n | MRR@25 | rank 1 | recall@25 | loss mass |
|---|---|---|---|---|---|
| pos-only | 96 | 0.6923 | 51.0 % | 99.0 % | 0.1262 |
| dual-mode | 124 | 0.5839 | 33.1 % | 98.4 % | 0.2205 |
| neg-only | 14 | 0.4606 | 21.4 % | 92.9 % | 0.0323 |
| mass <300 | 88 | 0.6748 | 44.3 % | 98.9 % | 0.1223 |
| 300–400 | 66 | 0.6330 | 43.9 % | 95.5 % | 0.1035 |
| 400–500 | 38 | 0.6170 | 39.5 % | 100 % | 0.0622 |
| 500–600 | 18 | 0.6507 | 50.0 % | 100 % | 0.0269 |
| 600–800 | 16 | 0.3845 | **6.2 %** | 100 % | 0.0421 |
| >800 | 8 | 0.3554 | **0.0 %** | 100 % | 0.0220 |
| [M+H]+ | 92 | 0.6871 | 47.8 % | 98.9 % | 0.1230 |
| [M-H]- | 10 | 0.4872 | 20.0 % | 100 % | 0.0219 |
| [M+CH2O2-H]- | 8 | 0.6500 | 37.5 % | 100 % | 0.0120 |
| formula known | 234 | 0.6210 | 39.7 % | 98.3 % | 0.3790 |

Bucket × polarity: C = 81 dual / 46 pos-only / 10 neg-only. Bucket × mass: C's 24 heaviest molecules
(>600 Da) carry 0.0641 of loss at 6 %/0 % rank 1. Bucket × formula-known is a single cell (all 1) — the judge
cannot produce a formula-unknown query unless the truth is absent, which is bucket A and is empty here.

**Why B is not the answer:** all 4 were in the pre-fusion top 25 (`fused_rank` 7, 16, 22, 23) and were pushed out
by the c19 slot-preserving re-sort inside crowded formula groups — the same four fall-outs `an_gate` lists
(7→25+, 16→25+, 22→25+, 23→25+). `an_gate` measured exactly this population
(22 hurt molecules, rank-1 lost 3 times) and found **no gate** — 34 preregistered arms, all negative on the frozen
test half — with an oracle cap of +0.0149. B is 4.5 % of the judged loss; the closest public arm, the 0.524
weak-group restore (+0.003), also covers this population, so B's money is already counted there.

## 3. Three ideas, different in kind, for bucket C

All three are rank-1 arbiters on the same 1↔2 swap geometry (that is where C's loss is), but they draw on three
different evidence sources. One (idea 1) is the safe one.

### Idea 1 (SAFE) — score-source switch at the top: promote the incumbent ranker's rank-1

*Reason tied to step 2:* 62 of the 137 C molecules have **engine-1's rank-1 sitting at shipped rank 2**, and
engine-1's own list scores 0.7605 against the shipped 0.6210 — the late z-fusion outvoted the one scorer that
already had the answer.

*Cheap test:* swap shipped ranks 1↔2 iff the rank-2 row is engine-1's rank-1 (`r2.v_rank == 1`) — no threshold,
no fitting, computable on the real board (`rank_rows` equivalent is already written per candidate).

*Measured:* **+0.0876 [+0.0556, +0.1197]**, 74 fires, 53 wins / 12 losses, precision 0.82; fit half 26/6
(+0.0935), test half 27/6 (+0.0827). Board forecast: **+0.001 [+0.000, +0.003]** from the public rank-1 arms
(§4; median of the same-family arms, upper end where the arm also protects a weak-group snapshot).

*Closed-list check:* `an_xmodel` is the mirror move (engine-1's rank-1 inserted at rank **2**; +0.0104 sim,
board ≈ 0); `an_veto`/`an_calib` gate on analog/neighbour evidence, not on the engine's own list; `an_gate`
undoes the whole rerank, not one pair. This direction was not run.

### Idea 2 — view-consensus arbiter: the engine's own ensemble beats its collapsed score

*Reason tied to step 2:* the fusion collapses 12 per-candidate model-view ranks (`f_model_views__*_rank`,
`f_fz_rank`, `f_fragnet__fn_rank`) into one ranker score; on molecules idea 1 does not fire, those views are the
only unused evidence about which of the top two the engine believes.

*Cheap test:* swap 1↔2 iff the rank-2 row wins a strict majority of the view-ranks where both rows are ranked
and wins ≥3 views (frozen rule, no threshold search).

*Measured:* **+0.0406 [+0.0107, +0.0705]** all (66 fires, 35/16); fit +0.0561, test +0.0276 [−0.0118, +0.0669].
**But 47 of its 66 fires are already idea 1's**, and on the 19 molecules idea 1 does not fire it is 1 win /
9 losses (−0.0171). Subsumed.

*Different in kind from idea 1:* it asks the engine's *internal ensemble*, not the engine's final ordering, and it
is not a learned pair model (`an_pair` trained on spectral pair features — NO-GO) nor a calibration (`an_calib`).

### Idea 3 — ion-form routing: ask the polarity view the pipeline did not choose

*Reason tied to step 2:* C is 81/137 dual-mode (rank 1 = 33 % vs 51 % for pos-only), and `an_neg` measured that
the spectrum model scores **zero on [M-H]- candidates**, so on a dual-mode query the two polarity views disagree
about rank 1 and the pipeline has no rule for which one to believe.

*Cheap test:* swap 1↔2 iff the rank-2 row wins **both** available polarity views
(`f_model_views__pol_pos_rank`, `pol_neg_rank`; 99 = not scored).

*Measured:* **+0.0128 [−0.0064, +0.0342]** (32 fires, 15/9); dual-mode only 9/4 (+0.0107). Incremental over
idea 1: 3 fires, 0 wins / 1 loss. Subsumed.

*Closed-list check:* `an_xadd` retrieves *anchors* from other ion forms (NO-GO); `an_neg` reweights negative-only
lists; neither routes between the two views the engine already computes.

**The cascade is the result:** idea 1 +0.0876 → 0.7086, then idea 2 −0.0171, then idea 3 −0.0021 → 0.6894.
The three evidence sources are not three levers; they are one lever seen three ways, and the judge's residual
after idea 1 is **82 % of the judged loss** (0.3106 of 0.3790), dominated by the 75 molecules with no engine-1
rescue and the deeper ranks of the other 62.

*(Tested and structurally dead, reported so nobody re-runs it: a transductive "the rank-1 candidate is a shared
decoy" rule — 234 of 234 shipped rank-1 keys are distinct, so the rule can never fire. Also measured: swapping
when the pre-fusion rank-1 was demoted (`r2.fused_rank == 1`) is **−0.0321**, and swapping on engine-2's rank-1
is **−0.0342** — the late fusion's rank-1 moves are right more often than the pre-fusion order, which is the
opposite of what idea 1's mechanism would suggest if read carelessly.)*

## 4. The cheapest test, run on the top idea

Script `analysis/deepseek/ag_c_rules.py` (rules) and `ag_final.py` (halves), on the frozen judge. All rules use
only the shipped top-25 rows' observable channel ranks/scores; none uses the truth identity. Swap arithmetic:
+0.5 if the truth was at shipped rank 2, −0.5 at rank 1, 0 otherwise; 10k paired molecule bootstrap, `rng(0)`.

| rule (frozen) | fires | W / L | precision | ΔMRR@25 | 95 % CI |
|---|---|---|---|---|---|
| **primary: rank-2 row is engine-1's rank-1** | 74 | **53 / 12** | 0.82 | **+0.0876** | **+0.0556 … +0.1197** |
| primary, fit half (107) | 38 | 26 / 6 | 0.81 | +0.0935 | +0.0467 … +0.1449 |
| primary, test half (127) | 37 | 27 / 6 | 0.82 | +0.0827 | +0.0394 … +0.1260 |
| rank-2 GLACIER > rank-1 GLACIER | 89 | 50 / 14 | 0.78 | +0.0769 | +0.0449 … +0.1090 |
| primary + shipped rank-1 is engine-1 rank ≥3 | 26 | 16 / 2 | 0.89 | +0.0299 | +0.0128 … +0.0470 |
| pre-fusion rank-1 was demoted (`fused_rank==1`) | 27 | 2 / 17 | 0.11 | −0.0321 | −0.0491 … −0.0150 |
| engine-2's rank-1 sits at rank 2 | 24 | 0 / 16 | 0.00 | −0.0342 | −0.0513 … −0.0192 |
| swap everywhere (reference) | 230 | 71 / 93 | 0.43 | −0.0470 | −0.1004 … +0.0064 |

**Board expectation for the primary rule: +0.001 [+0.000, +0.003].** This is not the sim CI scaled by taste —
it is the bracket of the public arms that make the same change:

| public arm (board) | change | score | Δ |
|---|---|---|---|
| `v214` (jiyuhao1213) on 0.521 | ICE+GL may not move rank 1 | 0.522 | +0.001 |
| `omerfarukmerey` 0.524 on 0.521 | undo overlay+AN2+ICE/GL on the weak group | 0.524 | +0.003 |
| same notebook, restore the old leader when the analog channel also picks it | rank-1 restore, all | 0.521 | +0.000 |
| 78-arms `APRIOR_KEEP1` off, E180X base 0.501 | prior may not change rank 1 | 0.505 | +0.004 |
| 78-arms `APRIOR_KEEP1` off, base 0.498 | same | 0.499 | +0.001 |
| 78-arms `APRIOR_KEEP1` off, base 0.506 | same | 0.506 | +0.000 |
| 78-arms `NNET_LOCK1` off, base 0.495 | network may not change rank 1 | 0.491 | −0.004 |
| 78-arms spectral-entropy rank-1 challenger | new rank-1 challenger | 0.495 | +0.000 |

Median +0.001, range −0.004 … +0.004. The midpoint (+0.001) is 1.1 % of the sim Δ — the same few-percent
transfer seen for engine-1/RR8-type offline wins — and it is **1/4 of the gold gap**. I report the bracket, not a
scaled CI, because the board's fusion is stronger than the fair sim's and the population differs.

## 5. Reading: where the last 0.011 actually is

1. **Not in the absent bucket, on this instrument.** A = 0 here, 38.8–44 % on the board, and every structural
   rescue tried (`an_gen`, `an_pool`, `an_origin`, `an_delta`, `an_xadd`, `an_self/2`) is NO-GO. The judge cannot
   improve on that verdict; it can only confirm it cannot see the bucket.
2. **Not in B.** 4.5 % of the judged loss, all 4 pushed out by the late re-sort, and `an_gate` showed no gate
   finds the hurt molecules (oracle +0.0149; 34/34 arms negative).
3. **C is the only bucket with mass**, and it splits 37.3 / 58.2: the first part is the engine-1 lever, whose
   entire board value is +0.000…+0.004 (measured, §4); the second part is 75 molecules where engine-1 and the
   fused list agree on a wrong rank-1 (43) or disagree with each other (32), and no cheap signal separates the
   truth on top of that.
4. **The late-rerank wallet is empty.** The 0.524 notebook already spent +0.003 undoing three rerankers on the
   weak group; every rank-1 arm on the public board lands in −0.004…+0.004. Adding a better rank-1 arbiter is
   worth ≤ 1 molecule on 125, and the private 400 can easily flip its sign.
5. **What the gap is made of.** 0.011 / 0.004 ≈ 3 molecules. Gold is ~3 isomer calls or absent-truth rescues
   better than 0.524, with 91 teams tied at 0.521. That is smaller than any bucket-level lever on this judge,
   which means the remaining points are model quality (the 75-molecule residual: same-formula NP isomers that no
   channel resolves) or absent-side recall — not a rerank rule. The honest next step is the isomer model (a
   ranker trained to separate same-formula NP isomers); the `an_key` slot audit is the only cheap open item left,
   and it can only stop a duplicate from occupying a slot, not find a new answer.

## 6. What this does not establish

- The board's per-bucket shares: the judge is all-present and harder (0.621 vs the board's 0.86–0.94 present-only
  mean RR), so 95.5 % is an upper bound on the board's share in C.
- The absent bucket's recoverability: not measurable here; `absent.md` stands.
- Any library-match idea: the fair judge zeroes library features, so the colder-library rule cannot be evaluated
  in this report; no such idea is proposed.
- The private-400 sign of the primary rule: the board bracket is 8 public arms, and +0.001 is one molecule.
- Formula-unknown behaviour: the judge has no such query with a present truth.

## 7. Reproduce

```
py -3.14 -X utf8 analysis/deepseek/ag_buckets2.py   # buckets + crostabs + C split  -> work/ag_buckets2.{json,txt}, *_rows.parquet
py -3.14 -X utf8 analysis/deepseek/ag_c_rules.py    # deployable 1<->2 rules + CIs    -> work/ag_c_rules.json, ag_c_rules_rows.csv
py -3.14 -X utf8 analysis/deepseek/ag_final.py      # primary rule by md5 half        -> work/ag_final.json
py -3.14 -X utf8 analysis/deepseek/ag_ideas.py      # view-consensus + transductive   -> work/ag_ideas.json
py -3.14 -X utf8 analysis/deepseek/ag_pol.py        # polarity-view routing           -> work/ag_pol.json
py -3.14 -X utf8 analysis/deepseek/ag_cascade.py    # overlap of the three rules      -> work/ag_cascade.json
```

Inputs (read-only): `work/out_v69-fair{0,1,2}/{rank_rows,eng1_rows}.parquet`, `sim_ranks.csv`, `sim_truth.csv`;
`work/msgpt/sim{k}_test.parquet` (adduct only, 119/234); `work/cache/train_structs.parquet` (truth formula).
Files written only under `analysis/deepseek/`. No Kaggle push, no submit, no web.
