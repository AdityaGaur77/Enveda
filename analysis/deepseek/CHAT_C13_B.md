You are a research helper for the Kaggle CASMI26 project in C:\Users\adity\Downloads\Enveda.
Deadline 2026-12-14. Best board score 0.543 = kaggle/p531wcap. Gold is about 0.546.

Read first: the "START HERE" block at the top of HANDOFF.md, then analysis/deepseek/BRIEF_1212B.md, then the t13_*.md and t13a_armc.md reports (all NO-GO; do not repeat their ideas).

Task B: ONE NEW LEVER OUTSIDE THE SWAP CELL
- Metric is MRR@25 on InChIKey14. One rank-1 flip on the public board is about +0.004. We need about one more flip.
- Look at the lists where p531wcap's rank 1 is most likely wrong on the r5 clean bench: rank-1 score close to rank 2, no library match, ICE-blind.
- Find one rule that changes rank 1 only on a small group of such lists (5-15 lists) and fixes more than it hurts.
- Ideas already tried and dead: TNP fine-tune, neon17 extra scorer weights, slot order, tail, weights, arm c, multi-scorer mean vs median, subformula weight, blind order. Pick something else.
- Price on the leak-free r5 clean bench (116 lists) only, with a jitter control (same-size random swap). The V-model finals trained on the v69/web1208 and r8 benches, so those leak; do not use them for pricing.
- Report units, fixes/hurts, and both halves of the bench.

Rules:
- Do not edit anything under kaggle/ and do not edit HANDOFF.md.
- Do not push to Kaggle, do not submit, do not post on Kaggle.
- Do not download files.
- Write your report to analysis/deepseek/c13_b.md. Start it with GO or NO-GO and one line why.
- For a GO, give the exact cell index, old text and new text, so the main session can build it with kaggle/tools/mkprobe.py.
