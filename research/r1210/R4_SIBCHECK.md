# SIB check (scoring chat, 12-10) — leak, overlap, membership-prior questions from main

Scripts: research/r1210/r2/sib_leakcheck.py (+ sib_leakcheck.csv), research/r1210/r2/sib_offbench.py.

1. Leak: NOT a duplicate leak. 38/195 bench queries have another np-example at Tanimoto >= 0.7. 0 of them share the
   query's formula; 32 share its Murcko scaffold; 8 are >= 0.9 (all different formula). The examples come in analog
   pairs (e.g. -OH vs -OMe of one scaffold). an_sib3 already drops exact FP twins. So the bench gain is real for
   "hidden molecule has an analog among the examples"; the open question is only whether the hidden set shares them.
2. False fires off-cluster: on 278 leak-free queries that are NOT np-examples (r5 150 + 24, r8 timsTOF 104 =
   enveda-180), lists = pools ranked by e160 weights: SIB fires 0 times (0 rescue, 0 break). The gate is self-closing:
   if hidden molecules are not example siblings, SIB ties r2b. This is not how a membership/popularity prior behaves
   (those fire on most lists; p524pop -0.064 moved ranks 2-5 on many lists).
3. Overlap with r2d/r2w: SIB's 7 bench fires do not intersect the r2b fires (an_sib3 overlap 0). r2d/r2w fires are
   on the same bench; SIB is applied after the swaps, so a list is never swapped twice by both unless r2* fired and the
   new rank 2 is an example sibling (an_sib3 handles this order).
Verdict: SIB = low-downside probe (ties if the hidden set has no example siblings, + if it has). GO as one slot.

## Reconciling with an_sib4 (Graphify chat: 1,236 non-example isobench lists, 25 fires, 3 rescue / 12 break)
Both results hold. Off-cluster, SIB fires rarely: 0/278 on e160-ranked leak-free lists, 25/1,236 (2.0%) on isobench
lists ranked by a weaker scorer (glacier_ft2 + metfrag + 0.25 pop; a weaker ranker leaves more wrong leaders and more
odd rank-2s, so 2% is an upper bound for our lists). But when it fires off-cluster it is net bad: per fire
(3 x 0.5 - 12 x 0.5) / 25 = -0.18 units. In-cluster (bench): 7 fires on 38 sibling queries (18%), 7/0 = +0.5 units per fire.
Break-even on the hidden set (~300 low-lib lists): off-cluster cost <= 300 x 2% x 0.18 = -1.1 units (upper bound;
~0 at our 0/278 rate); in-cluster gain = q x 400 x 0.18 x 0.5 = 36q units, q = share of hidden molecules that have an
analog among the 250 examples. SIB pays if q > ~3% (bench rate 20%; the visible enveda-180 truths have 0%).
So it all depends on P(hidden fires are in-cluster), which nobody can measure offline. Expected loss if q = 0:
<= -0.003 (at most ~1 public break). Expected gain if q is half the bench rate: ~+0.01. Holding SIB below r2d/r2w/r2x
is reasonable. Use it as a later probe or a final-pick variant only after r2* scores.
