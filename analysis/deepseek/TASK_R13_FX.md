# TASK R13_FX — failure anatomy -> one fixable bucket -> one board probe
Rules: write only under analysis/deepseek/. Never touch kaggle/ or HANDOFF.md. No push/submit. Never post.
Read SKILL_RULE.txt (antialgorithm) first. Report: analysis/deepseek/r13_fx.md (first line GO or NO-GO).

Situation: LB 0.531, gold 0.546 (+0.015 = about 4 net public rank-1 flips). Deadline 12-14, ~10 board slots.
Board record: rank-1 swap/lock rules are the safest change type; inserts at ranks 2-5, new candidate sources,
popularity/NP-membership priors and fusion-weight sweeps all lost. Offline judges were wrong 3 times.
ISDB-LOTUS was just tested NO-GO (gain = LOTUS-membership prior; analysis/deepseek/an_isdb.py).

Bench (leak-free, realistic lists): analysis/deepseek/work/web1208_v69_q.parquet, web1208_v69_cands.parquet,
web1208_v69_scores.pkl (old v69 pipeline top-25 lists for ~234 NP molecules; 195 of the 209 held-out
enveda-np-examples are inside; V-model scores per list member; build/score code in research/web1208/v69_rules.py,
central.py). Query spectra: analysis/deepseek/work/web1208_np_spectra.parquet. COCONUT pools: web1208_np_scores.pkl.

1. Sort every molecule into buckets: (a) truth rank 1; (b) rank 2-5; (c) rank 6-25; (d) truth absent, same formula as
   our leader; (e) truth absent, leader formula WRONG (truth formula reachable via another adduct / within 5 ppm);
   (f) truth absent and not in COCONUT. Count + MRR lost per bucket.
2. For each bucket find the signal that separates it (adduct, polarity, n spectra, precursor mass, rank-1/rank-2
   margins per scorer, scorer disagreement, library_max if present, formula ppm). Use AUC with a shuffled-label control.
3. Pick the ONE bucket with the biggest fixable MRR. Design one rule (rank-1 swap/lock preferred) that could run as a
   small step at the end of p531s (decoded code: analysis/outside/p531s_decoded/, cell_37_dec0.py = e160 fusion,
   cell_41.py = neural swap; say which variables it reads). Price it on the bench: 50/50 split, 200 seeds, CI,
   plus a random-jitter control (same fire count, random lists). Report fires, fixes, hurts.
4. GO only if the held-out half gain CI is above the jitter p95. Else NO-GO with the bucket table.

## ADDED 12-10 (known bench artifacts, MUST exclude)
1. On the v69 bench truths are always pool members (src 1 or 3, never src 2, never outside the 710k pool):
   any pool-membership / COCONUT / src rule looks good by construction. Do not use src or pool membership.
2. pool_meta np_likeness is finite only for src 2 -> an np_likeness gate picks wrong leaders (fake +0.16..+0.20). Do not use it.
3. The engine rankers saw the np-examples (np leak): engine rank/score features are optimistic on this bench. Say so in the report.
