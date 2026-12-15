# MAIN research log, 2026-12-10/11 (main session)

Best: **p531r2b = 0.535** (public). Gold ~0.546 (+0.011). Leader 0.591. Deadline 12-14.
Rule of thumb from the board: bench +3.0 units (v69, 195 lists) = board +0.004 (r2b).

## 1. Board map (all p531s one-change probes, public)

| probe | change vs p531s | score | delta | reading |
|---|---|---|---|---|
| r2b | arm b rank-2 swap, non-weak ICE-covered, 4/4 neural, cap 15 | **0.535** | +0.004 | WIN |
| c30, dpt, u6, nx, uq, ft, fl | various | 0.531 | 0 | tie (nx = no-op, see r14_npx) |
| st | STRAT off | 0.529 | -0.002 | STRAT helps a little |
| fa | FC never moves rank 1 | 0.527 | -0.004 | FC rank-1 moves help on non-library lists |
| pos | swap arm a skips neg-only lists | 0.527 | -0.004 | |
| xe / xn / ak | E180X / NPX / APRIOR_KEEP1 off | 0.526 | -0.005 each | all help |
| co3, fl2 | weak-group tail fill ranks 2-25 | 0.524 | -0.007 | **weak lists hold truths below rank 1** |
| n1 | N1C network consensus off | 0.521 | -0.010 | transductive signal is real on the board |
| a1 | analog to rank 1 on 10 lists | 0.519 | -0.012 | |
| dp, dvt | deep outsiders at 2/4/6 | 0.518 | -0.013 | |
| vt | VT overlay off | 0.494 | -0.037 | VT is the core stage |
| e1 | E1 group vote | 0.464 | -0.067 | |
| lo | P5+FR+D-L1+AN2 off | running | | |

## 2. Lessons

1. Every p531s stage we switched off was helping. Removing things is done; only additions can win now.
2. The only family that has won twice: neural-agreement rank-1 swaps (c2a +0.004 upstream, r2b +0.004).
3. The kz550 premise "weak group = rank 1 or absent" is wrong (co3/fl2 -0.007 by moving only ranks 2-25). r2b excluded weak lists only because of it.
4. Offline benches are blind to within-test-set relatedness: N1C was null offline (Nov, analysis/n1c) but worth +0.010 on the board. Same for chemotaxonomy co-occurrence (closed offline 11-08). Any transductive idea can only be judged on the board.
5. VT knobs are exhausted (Nov: kmax, c/c1, fill, strat, vt2 two-step, NB hook, npl, ~40 probes, all tie or lose). VT-off -0.037 shows it is core, not a lever.
6. NPX knobs are inert (r14_npx: visible leaders' p_np < 0.0065; nx tied exactly).

## 3. Live ideas, ranked (all built on p531r2b, cell 41 only)

| # | notebook | change vs r2b | bench (v69, lib<.825) | status |
|---|---|---|---|---|
| 1 | kaggle/p531r2d | arm b votes 3 of 4 on non-weak lists, cap 15 -> 30 | scoring chat R3: extra 12 fires 6/0, all 3/4 fires 23, +6.0 units CI [+3.0,+9.5], both halves > 0 | BUILT |
| 2 | kaggle/p531r2w | + rank-2 swap on weak ICE-covered lists, strict 4/4, own cap 15 | 7 fires 5/1, +2.0 (arm-b part), jitter p95 +1.0; halves fit +1.5 / test +1.0 (research/r1211/r3_rule.py) | BUILT |
| 3 | kaggle/p531r2x | r2d + r2w together (weak stays 4/4: 3/4 on weak breaks 7 right leaders) | sum of 1+2 | BUILT (stack) |
| 4 | r2c (not built) | r2b + cosmorin neon17 12-arch ranks 2-25 KEEP1 fusion (public 0.532 = +0.001); keep neon17 AFTER the swap cell | unpriced | needs cosmorin datasets merged |
| 4b | SIB (Graphify chat, research/r1211/R4_FOR_MAIN.md, cell research/r1211/sib_cell.py) | swap 1<->2 when rank 2 is a near-twin (Tanimoto >= 0.7, +0.2 over rank 1) of an enveda-np-example; lib<.825 | 7 fires 7/0, +3.5 vs jitter p95 +1.5, 0 overlap with r2b | **RECONCILED (R4_SIBCHECK.md last section)**: hidden gain ~36q units (q = share of hidden molecules with an analog among the 250 examples), cost <= -1.1 units; break-even q ~3%; bench q 20%, visible enveda-180 q 0%; worst case <= -0.003, q=10% ~+0.01. Rank: below r2d/r2w/r2x, spare-slot gamble. Earlier views: scoring chat R4_SIBCHECK.md = GO (no dup leak; 0 fires on 278 leak-free e160-ranked non-example queries, so worst case = tie). Graphify = NO-GO (an_sib4.py: 1,236 non-example lists -> 25 fires 3/12; 0 fires on 12 visible). Lesson: example-only bench inflates similarity-to-examples signals. Open check: the same leak risk for R* (V-models may have seen the examples) -> asked Graphify chat to price R* 4/4 and 3/4 on non-example lists |
| 4c | kaggle/p531net (built) | r2b + research/r1211/net_cell.py last: swap 1<->2 when a network-linked test molecule's rank 1 is a derivative/near-twin of rank 2 (Graphify R6) | 1,236 non-example linked lists, after N1C: 14 fires 8/1, +3.5, shuffled-link p95 +0.5, halves +1.5/+2.0 | BUILT; robust to list order (R6 s6: GLACIER-only 6/2 +2.0, MetFrag-only 9/1 +4.0, all above shuffled p95 +0.5); DER-deep (ranks 3-10) NO-GO; risk: VT/e160 after N1C may already use part of it |
| 5 | (idea) | transductive rank-1 vote: N1C neighbour score as an extra voter, or N1C_TAU 0.6 -> 0.5 | cannot be priced offline (lesson 4) | complex-domain board probe only. Bench price from scoring chat R5 (research/r1210/R5_FOR_MAIN.md): SIB-T (swap 1<->2 when rank 2 is a near-twin of a network neighbour's rank 1) 6 fires 4/0, +2.0 vs shuffled-ref p95 +0.5; 4/6 fires overlap SIB -> PARKED |

Gate for r2d/r2w/r2x (from the GPU commit log or c2a_real_audit.json): stats.b.eligible small on the 12 visible lists; fired_weak counts weak fires.
Expected if bench->board holds: r2d ~+0.004..0.008, r2w ~+0.003, r2x up to ~+0.01 => ~0.545 (gold line).

### Independent check of r2d (main, research/r1211/r3_rule.py, non-weak [M+H]+ lib<.825, n=60)
- 4/4 (= r2b): 11 fires 7/1, +3.0 (jitter p95 +3.0). 3/4-only extra: 12 fires 6/0, +3.0. r2d total: 23 fires 13/1, **+6.0, CI [+2.5,+9.5], jitter p95 +4.5**.
- Halves: fit +2.5 (p95 +1.5), test +3.5 (p95 +4.5, i.e. at the jitter line). Caveat: this region has truth at rank 2 more often than rank 1 (bench bias), so jitter is high; r2b still won on the board.
- 3/4 on weak lists: 13 fires 4/6, -1.0 => keep weak at 4/4 (r2x does).
- Hidden fire estimate: ~78 covered non-weak low-lib lists x 23/60 => ~30 fires (cap 30 fits).

### Leak-free off-example check (Graphify chat, R4_FOR_MAIN.md s4, an_rstar_off.py)
89 enveda-180 timsTOF lists held out of the V-model CV (88 pos-only = weak-like), ordered by sanpier 'san'. 4/4: 14 fires 3/1, +1.0 (jitter p95 +1.0); 3/4: 23 fires 5/1, +2.0 (p95 +1.0). Supports r2w (the neural agreement works off the examples); non-weak region untestable here (1 list). Note: 3/4 on weak-like lists is positive here but 4/6 on v69 -> keep weak at 4/4 (r2x).

## 4. Closed this round

- Rank-3 swap (all 4 prefer rank 3 over 1 and 2): 5 fires, 1 rescue / 4 breaks. NO-GO (also scoring chat R3).
- Rank-2 swap on ICE-blind non-weak lists: 0 net (scoring chat).
- Overnight: r14_npx NO-GO, r14_plant NO-GO (fires 4/400), r12_leader 5 ideas none live, r14_pick tool ok (its xe+pos pick rejected).
- Earlier (12-09/10): ISDB-LOTUS, water-loss rule, de novo dnv1, DreaMS-NP, test-time calibration, swap arm b to scorers' favourite, el ExtLib 0.70.

- Scoring chat R6 (research/r1210/R6_FOR_MAIN.md): arm a keep max-margin (beats jitter off-example); FC widening = no-op (cap never binds; scale 1.7 off-example at jitter line); ion-form prior = APRIOR rank-1 (lost, p531ak). Nothing to build.

- Scoring chat R7 (research/r1210/R7_FOR_MAIN.md): links on the weak group NO-GO (reach ~1-2 fires); links cannot recover absent truths (oracle parent + 22 one-step edits rebuild 3.9%). Caveat (main): its link counts come from data/test.parquet = train-derived visible file, not the hidden set.

- Helper A (research/r1212/A_FOR_MAIN.md): off-example miss buckets (r5 clean 116, pool-wide IPW): rank 1 29%, 2-5 7%, 6-25 31%, in DB >25 22%, no DB 10% -> rank-2 swap target is small off-example; biggest rank-1-fixable bucket = 6-25. V10/V9 prefer the wrong leader ~80% on misses, V11 prefers truth 57%. RIGID (rigid near-tie -> rank 1) NO-GO (halves disagree). Open: leak-free cross-formula bench to size the wrong-formula bucket.

- Helper B (research/r1212/B_FOR_MAIN.md): ns NO-GO (banany338 public: 3-of-4 cap 15 = 0.531, 3-of-4 + cap 40 = 0.527; off-example agrees). Neg-mode MetFrag NO-GO (already in base cell 9; soft form tied 11-28). N1C knobs NO-GO (TAU .5/.7 lose to .6; LAM .7 +0.0003..0.001 but 5x more rank-1 moves, amplifies bad links): keep .6/.35. B now builds a cross-formula leak-free bench (wrong-formula bucket).

- Helper A round 2 (research/r1212/SITE_FOR_MAIN.md): **SITE inside VT = lead**. VT rows = parent + one edit; PS scores all site isomers of a parent the same. SITE (ModiFinder-lite: which parent peaks shift by the precursor delta) picks the right site top-1 20.9% vs sanpier 15.0 vs wrong-spectrum control 13.9 (63 leak-free targets); sanpier+2z(SITE) 25.0, gain CI [+2,+14], both halves +. Code research/r1212/site_cell.py; patch = vt_core.score_one after `prior += _PS['w']*pse` + pid->parent SMILES map in _PS; [M+H]+ only; reach unpriceable (guess +0.005..0.012). Not built yet. **Skeptic NO-GO for a slot** (analysis/deepseek/skeptic_site.md): fair random baseline 13.4 -> gain vs sanpier +5.5 [-0.5,+11.5]; with VT's real 46-transform table truth generated for 33/63, gain +4.5 [-0.5,+9.5]; raises group tops through VT's c1 rank-1 gate -> realistic -0.002..+0.001. Only a gate-neutral version (reorder, subtract w*z before merge) would be safe.
- Cross-formula bench (108 leak-free r5): window #1 has a wrong formula 13.9%; FMAJ NO-GO; lead = soft MS2 formula model (MIST-CF), unpriced. ZODIAC-like / iterated N1C / confidence fusion NO-GO.

- Helper B round 2 (research/r1212/B_PARKED.md + xf_bench.py; reports/CASMI26 score raising methods.md): wrong-formula #1 14.8% confirmed (formula lock MRR .546 vs open .459; no cheap fix). Learned ranker NO-GO (lift = popularity). Adducts trustworthy (99.9% within 4.7 ppm). Gold-line disclosers: timsTOF-fine-tuned forward models (SpectraAI 0.558), ISDB-LOTUS candidates (DragonDu 0.546). Board-skeptic on SITE running -> analysis/deepseek/skeptic_site.md.

- Brainstorm agents (analysis/deepseek/br_*.md): BR_TOP NO-GO (top teams = domain-adapted training, e.g. SpectraAI MassSpecGym->train.parquet fine-tune; not a cheap change); BR_TRANS NO-GO (no transductive rule beyond N1C/NETSWAP/UNIQ survives controls; visible 400 rule out duplicates). BR_SIG / BR_GATE / BR_WILD died (ECONNRESET) unfinished -> continued 12-11 06:40Z.

- Round 8 ISDB (research/r1213/ISDB_FOR_MAIN.md): candidate source dead (99.5% of ISDB already in our pools). ISV = capped ISDB rank-1 vote (leader not in ISDB, same-formula rank 2-5 challenger cos>=0.30, e160 near-tie, lib<0.825, skip r2b lists, cap 15): web1208 bench 32 fires 16/3, +8.95, halves +4.5/+4.5; mostly a LOTUS-membership flip. CAVEAT (main): web1208 = enveda-np-examples ('deliberately common' NPs) -> membership inflated; board is the judge. BUILT kaggle/p531isv (cell at index 42) + dataset staged work/ds_isdb (45 MB, CC BY 4.0) -> needs user OK to upload as private ditygr/casmi26-isdb-lotus-pack.

## 5. Final picks (12-14)

Plan (scoring chat R6, r14_pick coin prior; r2b P(private > copy) ~0.69):
- A: a probe >= 0.537 -> that probe + r2b.  D: two different probes >= 0.537 -> both, not r2b.
- B: best = 0.535 -> r2b + the tied probe with fewest extra changes (sib > r2w > net > r2d > r2x).
- C: all <= 0.533 -> r2b + best probe if >= 0.533, else u6. Never the plain copy.
- r14_pick's tail model is not valid for r2c (re-sorts ranks 2-25).


Never the plain copy. Candidates now: p531r2b (0.535, unique). Second pick = the best of r2d / r2w / r2x / r2c on the board.

- 12-11 07:50Z LEAK (FT chat, FT_FOR_MAIN 4b): r8 is inside jnliang cv_train_mask (103/104); V-models trained on r8. r8 neural prices (R4 off-example, an_rstar_off, A_FOR_MAIN r8 rows) are leaky. r2b is already on the board, so no change to it. r2d/r2x/ISV priced on web1208 (195): overlap with cv_train asked, PENDING.
- 12-11 08:00Z: web1208/v69 (195) all in FINAL checkpoints' training (191 TimNP-CV-500, 4 cv_train) -> r2d/r2x/ISV prices leaky via finals. Leak-free reprice would need cv-checkpoint inference on v69. Not done; board judges.
- 12-11 17:50Z BOARD: r2w 0.539 NEW BEST (weak ICE-covered 4/4 rank-2 swap, cap 15). pst 0.535, sib 0.531, net 0.527, sn 0.523. Leak-free N1: r2d/r2x additions neutral, ISV -0.5. FT cv arms: +0.015 MRR on TimNP-CV-500 (crashed at pick; fixed).
- 12-11 20:10Z V11-TNP eval on r5 clean: neutral to slightly negative (B_replace r5 -0.33u, test -0.04u). TimNP-CV-500 gain (+0.022 MRR) does not transfer to the pipeline lists. tnw/tnc on board for the record.
