# TASK_R6_E1 — is the "E1 multispectrum vote" a real rank-1 signal? (leak-aware)
Read analysis/deepseek/BRIEF_1208.md first. New public idea (swx7ppj, title says 541, NO board score shown):
code = analysis/outside/r1208b_casmi26-e1-multispectrum-adjudication-541/cell_39.py (adjudicate + run_e1) and the
neural_scores.py change in cell_06_dec0.py there (dumps per-spectrum sanpier-v1 scores).
Rule: group a molecule's spectra by (polarity, adduct, 10-eV CE bin); per group take median(score_rank2 - score_rank1);
swap ranks 1/2 when >=2 groups have a winner and >=2/3 of them favour rank 2. We already queued it on the board (p531e1).
Your job: predict its sign and find a better version BEFORE the board answers.
1. Build a multi-spectrum bench: molecules with >=2 (adduct,CE-bin) groups, truth + its closest same-formula rival
   (rival = top non-truth by a baseline score). Prefer enveda-np-examples (timsTOF, 250 structures; see HANDOFF.md
   "Panel" and analysis/formula_eval/) — LEAK: name which scorer saw which molecules (an_xaudit.md: FPNet A never saw
   np-examples; sanpier v1 / V11 may have). Use the scorer that is cleanest on that set; say so.
2. Measure: when the baseline puts the rival at rank 1 and truth at 2 (and vice versa), how often does the E1 group
   vote pick the truth? Compare to (a) mean-over-spectra vote, (b) single-group vote, (c) min_groups 3, win frac 1.0,
   (d) weighting groups by n_spectra. Report precision of a swap = P(truth | swap fires), fires per 400, net flips.
3. Board pricing: public LB has ~125 molecules; one net rank-1 flip ~ +0.004. Give expected dMRR per arm with CI.
Report: analysis/deepseek/r6_e1.md (start with GO/NO-GO for: keep E1 as is / tighten / loosen).
ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.

CONTROL (required): tie-averaged MRR@25 is convex in rank, so small random score jitter alone gains ~+0.003 (ideas3_dsv4f.md). Every arm must also report a random-jitter control (same lambda grid, >=100 draws, fit-selected) and beat it.
