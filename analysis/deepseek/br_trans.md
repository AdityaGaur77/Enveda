NO-GO

No test-set-level rule beyond N1C/NETSWAP/UNIQ survives its controls on the linked-isobench proxy. Three
mechanisms were priced; the two that matter score +0.5 (below its own random tie-break control) and −3.5, and
the +0.5 becomes exactly 0.0 on the sub-population the hidden set actually offers. The proxy contains almost
none of the structure the task is about, and the visible 400 show why and rule out duplicates as well.

# Defaults rejected

The three things most people would try first on "test-set-level structure". None of them is used below.

1. **Lower the N1C cosine gate / take the transitive closure of the link graph.** The first knob: TAU .5
   already gives 1,058 links instead of 385. Rejected because it is more of the same evidence, not a new one,
   and R6 already swept .5/.6/.7 (still positive at .7, so the direction is known and priced). A rule has to
   read something NETSWAP does not.
2. **Cluster the 400 test spectra and vote / label-propagate inside a cluster.** The textbook transductive
   move, and wrong here for a project reason: N1C *is* the soft vote, and the board says N1C off costs −0.010.
   A hard cluster vote is N1C with the knob at 1.
3. **Generate A's structure from a neighbour by an edit and promote it.** Already closed twice: R7 measured
   generated-candidate recall 0.41 given an edit path (0.02 from a random anchor), and DER-deep (promote the
   only edit partner from ranks 3-10 to rank 1) was 2 fixes / 8 breaks.

# What actually exists (measured, not assumed)

**Proxy.** The R6 bench: 1,236 non-example lists, 31 same-formula candidates each, stand-in order, then the
cell_15 N1C rerank (LAM .35, TAU .6). Rebuilt here with der2.py's harness: 277 lists moved, 9 rank-1 changes,
672 / 142 rank-1/2 right after N1C (668 / 141 before), N1C MRR gain 2.99 raw = **1.5 units** on the scale used
below (0.5 per rank-1 flip; this reproduces der2.json exactly, so prices are comparable to R6's NETSWAP +3.5).

**Visible 400.** `data/test.parquet`: 400 molecule_ids, 1,213 spectra, precursor 247-440 Da, same instrument
as the hidden run. It is train-copies, not the hidden set, so it is used only as a structure census here.

| structure | proxy | visible 400 |
|---|---|---|
| same compound under several molecule_ids | **0 pairs**: every bench mid is a distinct InChIKey-14 compound | **not present**: of the 34 same-mass pairs, the best single-spectrum cosine is .68 and none is >= .9 |
| isomer pairs (same formula, different key) | 1,140 formula groups, 176 lists in one (67x2, 10x3, 3x4), 115 pairs; top-25 Jaccard median .72 | **34 pairs** (42 molecules) within 5 ppm, same adduct; 5 ppm <= .0022 Da here, far below the smallest formula gap (.0126 Da), so they are genuinely same-formula |
| derivative families | 380 N1C links >= .6, **367 of 380 with \|dm\| > 0.5 Da**; 2,141 mass-only pairs (2,058 not N1C links) | **110 N1C edges**, **all 110 with \|dm\| > 0.5**, **0 same-formula edges**; 89 of 110 have w < .75, only 1 above .95 |

Three facts decide the task:
- **The proxy cannot price the duplicate case at all**, and the visible 400 say there is no duplicate case: no
  two molecule_ids have a near-identical spectrum (max single-spectrum modified cosine over the 34 same-mass
  pairs is .68), so "the same compound under several molecule_ids" does not occur in the only 400-molecule
  sample of this instrument we can see.
- **Isomer pairs are invisible to N1C**: 0 of the 110 visible N1C edges is same-formula, and only 13 of 380
  proxy links are. In the proxy, splitting N1C's own edge set: all 380 links +1.5, the 367 derivative links
  +1.51, the 13 same-formula links **−0.23** (random 13-edge subsets: mean +0.01, p95 +0.29). N1C is a
  derivative mechanism; there is no isomer half to gate.
- **The derivative family is the only transductive structure with mass**, and it is already NETSWAP.

# Priced rule 1 — TRANS-V: a shared rank-1 across two same-formula lists is a decoy

Two lists with the same formula hold two *different* truths, so if both rank the same structure c first, at
most one is right. Keep c in the list with the larger z-margin (s1 − s2), swap ranks 1↔2 in the others.

| variant | fires | rescues / breaks | gain | jitter p95 | random-tie p95 | halves |
|---|---|---|---|---|---|---|
| all same-formula collisions | 15 | 2 / 1 | **+0.5** | −1.0 | +1.0 (mean −0.2) | 0.0 / +0.5 |
| only pairs that are **not** N1C links (= what the hidden set offers) | 10 | 1 / 1 | **0.0** | −0.5 | — | 0.0 / 0.0 |

Why it fails: the premise holds but there is nothing to win. Of the 30 lists in the 15 collisions, only 4 have
their truth at rank 1 and only 3 at rank 2; the rest sit at ranks 3-24, where a 1↔2 swap does nothing. The
max-margin member is correct in only 3 of 15 collisions, worse than a coin, while swapping a random member
scores +1.0 at p95 — the tie-break is not doing the work. NO-BUILD.

# Priced rule 2 — mass-only families (DER/SIM without the cosine gate)

R6's DER/SIM only see derivative pairs that pass the N1C cosine gate. A real aglycone/glycoside/acetyl series
can have quite different MS2, so the pair is invisible to N1C. Build edges from the mass alone: same adduct,
\|dm\| > 0.5 Da, \|dm − delta\| <= 3 mDa for one of 25 common biosynthetic substitutions (CH2, O, H2O, CO2,
C2H2O, C6H10O5, C6H8O6, C6H10O4, C5H8O4, SO3, ...), then run the R6 DER test (swap A's 1↔2 if A's rank 2 is an
exact substructure of the neighbour's rank 1 and A's rank 1 is not) and the SIM test.

| rule | fires | rescues / breaks | gain | jitter p95 | halves |
|---|---|---|---|---|---|
| DER-mass | 40 | 7 / 14 | **−3.5** | −5.0 | −2.5 / −1.0 |
| SIM-mass | 30 | 6 / 10 | **−2.0** | −3.5 | −1.0 / −1.0 |
| union | 54 | 10 / 17 | **−3.5** | −7.5 | −2.0 / −1.5 |

The fires do beat the 4.7:1 base rate (2.4:1 for the union) and they beat the jitter control for their fire
count (a random 40-list set is about −8.5, p95 −5.0), so the mass-difference condition carries real signal. It
is still a net loss: at 3 mDa a mass difference that matches a common substitution is mostly a coincidence, and
the substructure test then fires on pairs that are not a series. The cosine gate is what makes DER work; the
mass-only family is weaker signal spread over 3x more fires. NO-BUILD.

# Priced rule 3 — make the derivative family precise instead of wider?

NETSWAP fires per edge (one neighbour is enough). Two test-set-level tightenings on the same post-N1C lists:
hub consensus (fire only with >= 2 supporting neighbours) and reciprocal support across the edge.

| rule | fires | rescues / breaks | gain |
|---|---|---|---|
| DER, >= 1 neighbour (NETSWAP as built) | 5 | 3 / 0 | +1.5 |
| DER, >= 2 neighbours | **0** | — | 0.0 |
| DER, reciprocal only | **0** | — | 0.0 |
| SIM, >= 1 neighbour | 12 | 6 / 1 | +2.5 |
| SIM, >= 2 neighbours | 1 | 1 / 0 | +0.5 |

(Reference arms: DER jitter p95 +0.50, halves 0.0 / +1.5; SIM jitter p95 −0.50, halves +1.5 / +1.0. The
tightened variants fire 0-1 times on 1,236 lists, so no control can even be estimated for them.)
No headroom: the link graph is sparse (most linked lists have 1-2 neighbours), so a precision gate buys nothing
and would only risk switching NETSWAP off. NO-BUILD.

# Ideas (all NO-BUILD on this evidence)

1. **Iso-pair veto cell.** One change: append one cell after cell 41 that groups the 400 lists by molecular
   formula (candidate formula from the mass window; same adduct; within 5 ppm), skips any pair that is an N1C
   link (cosine >= .6 — such a pair may be one compound under two ids), and when two lists in a group have the
   same rank-1 structure, swaps ranks 1↔2 in the one with the smaller rank-1/rank-2 margin. **Price: 0.0** on
   the proxy (10 fires, 1 rescue, 1 break); +0.5 only if N1C-linked pairs are included, which the visible 400
   say never happens (0 same-formula N1C edges). **Risk:** ~34 hidden pairs → ~4 collisions at the measured 13%
   rate, i.e. 2-4 flips ≈ ±0.008-0.016 board with no measured edge; and if a pair is one compound under two
   molecule_ids the swap is a certain loss. Not worth a slot at 0.535 with 3 days left.
2. **Mass-only derivative edges in the net cell.** One change: replace the net cell's link test with "same
   adduct and \|dm − delta\| <= 3 mDa" (no cosine), leaving the DER/SIM body as built. **Price:** −3.5 — the
   wider family is noise. **Risk:** removes the guard that keeps the cell from firing on unrelated molecules,
   and the cell is already on the board.
3. **Hub-consensus gate on the net cell.** One change: add `if support < 2: continue` to the cell's pair loop.
   **Price:** 0 fires on the proxy, so unmeasurable; on the visible graph 110 edges over 114 molecules means
   most nodes have one neighbour, so it would fire on almost nothing. **Risk:** silently disables the only link
   rule with a positive price.

# Recommendation

No new cell. The test-set-level structure that exists and pays is the derivative family, and it is NETSWAP.
The isomer family is real (34 pairs in the visible 400) but its only available action, the shared-leader veto,
prices at zero and has a measured 50/50 tie-break. The duplicate family does not exist in the data we can see.
If a slot has to be spent, spend it on nothing here; keep the three held ideas (r2d, r2x, r2c) ahead of these.

# Files (all under analysis/deepseek/)
- `br_trans_p1.py` -> `work/bench_trans.txt`, `.json` — formula census, TRANS-V, jitter/random-tie/halves
- `br_trans_p2.py` -> `work/bench_trans2.txt` — mass-only families (DER/SIM, 25 substitutions, 3 mDa)
- `br_trans_p3.py` -> `work/bench_trans3.txt` — N1C mass split + random-subset control
- `br_trans_p4.py` -> `work/test_graph.txt`, `.json` — visible-400 N1C graph, |dm| split, 5 ppm pairs
- `br_trans_p5.py` -> `work/bench_trans5.txt` — TRANS-V on the hidden-population subset, per-collision margins
- `br_trans_p6.py` -> `work/bench_trans6.txt` — hub-consensus / reciprocal gates on NETSWAP
- `br_trans_p7.py` -> `work/test_dup.txt`, `.json` — max single-spectrum cosine of the 34 same-mass pairs
- `br_trans_p8.py` — visible precursor range (247-440 Da, so 5 ppm implies same formula)
