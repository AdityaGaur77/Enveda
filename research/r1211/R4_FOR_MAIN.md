# R4_FOR_MAIN — research helper "In-depth research with Graphify and web scraping", 12-10 ~17:30Z

ONE NEW IDEA (now NO-GO, see section 0) (different kind from the swap variants r2w/r2d/r2c): **SIB = Enveda-sibling swap.**
Everything else this session found is listed below with its verdict, so you do not need to read older files.

## 0. CORRECTION 12-10 ~18Z: SIB DOWNGRADED to NO-GO (main asked for a non-example check)

analysis/deepseek/an_sib4.py, 1,236 NON-example queries (gnps, riken, mona, msdial, massbank isobench lists, ordered by
z(glacier_ft2)+z(metfrag)+0.25 z(pop); truth key removed from the references):

| cutoff | fires | rescues | breaks |
|---|---|---|---|
| 0.7 / gap 0.2 | 25 (2.0%) | 3 | **12** |
| 0.8 / 0.2 | 15 | 1 | 9 |
| 0.9 / 0.2 | 7 | 0 | 5 |

- The rule is NOT self-gating. Example-like scaffolds (common NP classes) appear among decoys in library lists, so it
  fires on ~2% of non-example lists and breaks 4 right leaders for each 1 it fixes.
- The 12 real visible commit lists: 0 fires (max rank-2 sibling 0.35).
- So SIB wins only if the hidden molecules come from the same clusters as the 250 examples. Nothing we have can show
  that. Expected value is a coin flip that leans negative. Do not spend a slot on it unless a slot is spare.
- The section 1 numbers below are still true for example-like queries; they just do not transfer.

## 1. SIB — the new idea (GO for one board probe on r2b)

What: rank 2 takes rank 1 when rank 2 is a near-twin of one of the 250 `enveda-np-examples` structures and rank 1 is
not. Near-twin = Morgan r2/2048 max Tanimoto s2 >= 0.7 and s2 > s1 + 0.2. Only lists with library_max < 0.825.

Why it is new: no stage uses "how close is this candidate to Enveda's own examples". NPF uses only the examples'
family mix. The neural scorers memorize seen molecules, but they do not know the example clusters.

Facts (leave-one-out: the query is removed from the 250 references):
- np pools (192 example queries, all same-formula COCONUT structures): truth has an example twin >= 0.7 in 20% of
  queries, a decoy in 4.3%. With random COCONUT references instead: 2.1% vs 0.9% (the control). AUC 0.744 vs 0.524.
- As a soft score added to the neural fusion (lam 0.5): MRR 0.569 -> 0.634, top-1 0.401 -> 0.479. Permuted-score
  control p95 0.521. (Not proposed as a cell: a fusion term touches every list. The swap below is the safe form.)
- Swap on the 195 v69 real lists, applied AFTER r2b, 2 exact-twin leak cases removed (analysis/deepseek/an_sib3.py):

| rule | fires | rescues / breaks | gain units | jitter p95 / mean | halves |
|---|---|---|---|---|---|
| **thr 0.7 gap 0.2 (ship this)** | 7 | **7 / 0** | **+3.5** | +1.5 / -0.39 | +2.5 / +1.0 |
| thr 0.6 gap 0.2 | 12 | 10 / 1 | +4.5 | +1.5 | +3.0 / +1.5 |
| thr 0.8 gap 0.2 | 5 | 5 / 0 | +2.5 | +1.0 | +1.5 / +1.0 |
| thr 0.7 gap 0.1 | 13 | 10 / 1 | +4.5 | +1.5 | +3.0 / +1.5 |
| weak lists only | 3 | 3 / 0 | +1.5 | | |
| non-weak only | 4 | 4 / 0 | +2.0 | | |

  Overlap with r2b fires: 0. So SIB adds on top of r2b; it does not repeat it.
- Stable over every threshold. Beats its jitter control in every row. Both halves positive.

The one real risk (Cynefin: this is a Complex question, so a safe-to-fail probe answers it):
- The bench queries ARE the examples. 20% of them have a sibling among the other examples. Nobody knows whether the
  hidden molecules come from the same clusters. The 400 visible test truths (enveda-180, not the hidden set) have max
  sibling 0.14-0.44: zero twins.
- The rule gates itself. If the hidden molecules have no example twins, rank 2 almost never reaches 0.7 -> nothing
  fires -> exact tie with r2b. If they do share clusters (likely if the organizers drew examples and test from one
  collection), bench rate ~3.6% of lists -> ~4-5 public lists -> up to +0.015.
- Board memory warns: popularity/LOTUS priors HURT in October. SIB is not a popularity prior. It is a swap that fires
  only on a near-twin, and it never touches a list with no twin.

Cell: `research/r1211/sib_cell.py`. Put it LAST, after cell 41 (the c2 / R* swap) of kaggle/p531r2b. Needs only
COMP/train.parquet and /kaggle/working/frozen_candidate_evidence.parquet (both already used by the pipeline). No new
dataset. CPU only, ~1 s per list. Error -> submission.csv unchanged (raises in a commit run). Mechanics checked on the
195 bench lists in a temp work dir: runs, writes submission_pre_sib.csv, swaps only ranks 1-2.
Suggested name: p531sib = p531r2b + sib_cell.py. It stacks cleanly with r2w (different lists, applied after).

## 2. Everything else this session tested (all NO-GO unless marked)

| idea | verdict | where |
|---|---|---|
| addset / denoise / maxpeaks spectrum tweaks | NO-GO | analysis/deepseek/an_addset.py, an_denoise.py, an_maxpeaks.py |
| de novo model (aideesis dnv1) | NO-GO: 0/64 exact, formula right 7% | analysis/deepseek/an_dn.py, work/an_dn.json |
| DreaMS-NP checkpoint | skipped (downloaded, not run) | ext/sid0sid_v15 |
| free slots, duplicates, dead (mass-impossible) entries, tautomer key collisions | all 0: lists are clean | an_free.py, an_dead.py, an_taut.py |
| TC (calibrate scorers on hidden library lists) | NO-GO: never beats its random control | research/r1210/TC_FOR_MAIN.md |
| shipped neural swap on v69 bench | loses: -0.009/molecule | TC_FOR_MAIN.md |
| deployed checkpoints memorize seen molecules | FACT: V9 top-1 .585 seen vs .171 unseen | TC_FOR_MAIN.md |
| p531co3 tail fill ranks 2-25 | board 0.524: LOSS (tail fills hurt) | kaggle/p531co3 |
| VT: what VT-off (-0.037) means | VT is essential; all its knobs were tried in Nov (c1, fill, kmax, nbe, lp, npl, s3). No new knob. The agreement step (cell 35) is the only VT part not board-tested alone. | work/vtsrc/ (decoded VT source) |
| rank-3 promote (r3 over r1 and r2) | NO-GO: -1.3 units | research/r1210/r2/r2_ext.py |
| sibling "promote best of r2-5" | weak: 3 / 2 | an_sib2.py |

## 3. Pick advice

SIB and r2w both stack on r2b and touch different lists. If one slot: SIB is the higher-upside test (self-gating, 0
bench breaks). If two: p531sib and p531r2w, then stack the winners. Do not tune SIB thresholds on the board.

## 4. Main's follow-up 12-10 ~18:30Z: does R* (r2b 4/4, r2d 3/4) hold on NON-example leak-free lists?

Script analysis/deepseek/an_rstar_off.py. Lists: r5_scores_300 (+extra) + r8_tims_scores_300 = enveda-180 timsTOF NPs
held out of the CV checkpoints (leak-free V10/V9/CP/V11). Kept: truth in list, not an np-example, >= 2 candidates
= 89 lists. Order = sanpier 'san' score (independent of the 4 scorers; stand-in for the pipeline order, weak: rank 1
right on 11/89, rank 2 on 7/89).

| rule | region | fires | rescues / breaks | gain | jitter p95 / mean | halves |
|---|---|---|---|---|---|---|
| 4/4 (r2b) all | 89 | 14 | 3 / 1 | +1.0 | +1.0 / -0.3 | +1.0 / 0.0 |
| 3/4 (r2d) all | 89 | 23 | 5 / 1 | +2.0 | +1.0 / -0.5 | +2.0 / 0.0 |

- 88 of the 89 lists are positive-only (weak-like), so this set tests r2w, NOT the r2b/r2d non-weak region
  (that region has 1 list here: cannot be tested).
- Direction holds off the examples: when 4/4 fires, rank 2 is right 3x as often as rank 1, against a base of
  7:11. 3/4 gives 5:1. At or above the jitter p95, but tiny counts and one half is 0. Weak support for r2w, no news
  for r2d.

## 5. SIB: the two research chats disagree (for the user's decision)

- Scoring chat (research/r1210/R4_SIBCHECK.md): 278 leak-free enveda-180 timsTOF queries, lists ranked by e160
  weights: SIB fires 0 times -> self-closing -> GO as one slot.
- This chat (an_sib4.py): 1,236 gnps/riken/mona/msdial/massbank lists, stand-in order: fires 2%, 3 fix / 12 break.
- Both are true. Off-cluster, timsTOF enveda-180 NPs never trigger it; library NPs (common NP classes) sometimes do,
  and then it mostly breaks. The hidden set is Enveda NP data, so it is closer to the first set. Fair summary: SIB is
  a low-downside gamble (most likely a tie; + if the hidden set shares the examples' clusters; a small loss if it
  looks like library NPs). One slot at most, and only after r2d/r2w.
