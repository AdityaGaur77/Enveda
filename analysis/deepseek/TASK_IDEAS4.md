# TASK_IDEAS4 — find ONE new idea through your assigned LENS (given in the message)
Goal: CASMI26 MRR@25 on InChIKey14. Best board 0.524 (kaggle/p524, decoded cells in analysis/outside/p524_decoded/).
Gold ~0.540 (+0.016 = about 4 rank-1 flips on the ~125 public molecules). Deadline 2026-12-14.
Read HANDOFF.md lines 1-120 first (NO-GO list, board history). Dead families (do NOT propose): popularity priors in any
sign, rerank features/gates on existing channels, peak-dropout, tautomer-max, diagnostic-ion rules, CE fragmentation
paths, cheap bond-cut fragmentation, ring/positional/substitution priors, consensus spectrum, row-variance, batch
recurrence, hub deflation, list blending/RRF of public notebooks, analog slot allocation, pool/library growth.
Key facts: ~39% of board truths are absent from our 25-list (truth sits at median rank ~622 in a ~14k PubChem tier).
Offline rerank wins transfer to the board at ~2%. bench_npc predicted the board sign on popularity; v69-fair did not.
Tie-averaged MRR is convex: random jitter alone gains ~+0.003, so every arm needs a random-jitter control.

LENSES (use only yours):
 A organizer: how the hidden test was built (data/test.parquet columns, adducts, CE, instruments, ids, ordering). Find
   legal structure we do not use. No label leakage.
 B metric: the exact scoring (InChIKey14 after RDKit tautomer canonicalisation). Find wasted slots or key mismatches in
   our lists (work/p524_out/eng_lists.json, candidate_audit.json, kaggle commit outputs) - e.g. two slots with the same
   key14, salts/charges/isotopes that score as different keys, stereo forms.
 C coverage: which test molecules get NO strong scorer in p524 (ICE/GL cover only some adducts/modes, see cell_40.py
   covered_only and _fw_proxy; library match; negative mode). Count them in data/test.parquet. Propose the cheapest
   scorer for the uncovered group and estimate the upper bound.
 D ledger: read the full board history in HANDOFF.md (all LB rows). Find the 5 biggest board jumps and name the untested
   nearest neighbour of each (same mechanism, new setting). Rank by expected board gain.
 E time: the Kaggle rerun has ~9 h; p524 budgets (ICE/GL 1500 s each, _fw_budget, 8.75 h guard). Find stages that are
   cut by time or that leave a GPU idle (T4 x2), and what more compute would buy.

Deliver: analysis/deepseek/ideas4_<lens letter>_<model short>.md (<= 450 words). Line 1 = PENDING while working, then
IDEA or NOTHING. Give: the idea, the evidence (numbers you measured), an expected board gain with reasoning, and the exact
cell/line in p524 it would change. Measure, do not guess. A cheap kill test where possible.
Rules: write only under analysis/deepseek/; never edit kaggle/ or HANDOFF.md; never push or submit to Kaggle.
ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.

CONTROL (required): tie-averaged MRR@25 is convex in rank, so small random score jitter alone gains ~+0.003 (ideas3_dsv4f.md). Every arm must also report a random-jitter control (same lambda grid, >=100 draws, fit-selected) and beat it.
