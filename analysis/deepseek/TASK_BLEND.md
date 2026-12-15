# TASK_BLEND — two different pipelines in one notebook (big idea)
Context: HANDOFF.md line ~984: "second engine with RRF +0.013 to +0.023" (public history); line ~1476: a blend of two
pipelines was dropped only because of the time limit. Our 0.514 line is kaggle/p514-kz. Older, structurally different
lines: the 0.487 LightGBM isomer reranker (ref_notebooks/, kaggle/), the 0.480 neural ensemble (kaggle/nn480).
Do:
1. Runtime budget: from logs/notebook timings, how many minutes does p514-kz use on the hidden rerun (400 molecules, T4)?
   How much is left of the 9 h (GPU) / 12 h (CPU) limit?
2. Complementarity: on a leak-free offline set (see memory: sanpier holdout + timsTOF held-out; analysis/r1bench,
   analysis/isobench), how often is the 0.514-style list wrong at rank 1 while the second line is right? Oracle union top-1.
   If no saved lists exist, say which ones are cheapest to make.
3. If oracle gain >= +0.05 top-1 and time fits: design the RRF/weighted blend cell (which engine, which weight).
Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first. Be honest: NO-GO is a fine answer.
Write analysis/deepseek/blend.md.
