# BRIEF 2026-12-08 — read this before your task
Competition: CASMI26, metric MRR@25 on InChIKey14 (RDKit tautomer canonical, stereo stripped). 400 hidden molecules; the
public board uses ~125 of them, so one rank-1 flip = ~+0.004. Deadline 2026-12-14. Our best = 0.524 (p524). Gold ~0.540.
NEW BASE: public 0.531 notebooks (we are re-running copies now):
  - kaggle/p531s/casmi26-p531s.ipynb (sanpier "Neural Rank-1 Swap"), decoded cells: analysis/outside/p531s_decoded/
  - kaggle/p531m/casmi26-p531m.ipynb (mizeroluckygall six-model fusion + swap), decoded: analysis/outside/p531m_decoded/
  - p524 decoded (old base): analysis/outside/p524_decoded/ and p524_dec2/
  Lineage: p524 (0.524) -> jnliang e160 (0.526: 6-model KEEP1 isomer fusion: ICE, GL + 4 neural forward scorers V10, V9,
  V7 CrossPhys, V11 isomer cross-attention; H1N1 GL policy) -> analog TOP_NEIGHBOURS 12 (0.527) -> neural rank-1 swap on
  ICE-blind lists, 4/4 neural agreement, cap 15 lists, skip library_max>=0.825 (0.531).
Public notebooks + their notes (board-measured arms!): ref_notebooks/1208/*/ (*_md.txt = all markdown of each notebook).
Board facts we measured: popularity promotion of isomers = -0.064 (never add popularity). STRAT weak group with negative
mode = -0.007. ICE budget 2700 s = 0. STRAT lib_tau 0.90 = 0. Offline rerank wins transfer to the board at ~2%; bench
work/r1bench/bench_npc.json predicted the board sign on popularity, the v69-fair judge did not.
Dead families (do not propose): see HANDOFF.md lines 1-25 and analysis/deepseek/SKILL_RULE.txt.
CONTROL: tie-averaged MRR is convex; random score jitter alone gains ~+0.003. Every offline arm must beat >=100
fit-selected jitter draws. Use md5 fit/test halves, bootstrap CIs, rank-1 W/L.
Rules: write only under analysis/deepseek/; never edit kaggle/ or HANDOFF.md; never push or submit to Kaggle.
Report: Line 1 = PENDING while working; then GO / NO-GO / IDEA / NOTHING. <= 500 words. Numbers you measured, not guesses.
