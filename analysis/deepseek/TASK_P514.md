# Job: the new public 0.514 line — what moved, and what to try next

Rules: TASK_BIG_COMMON.md (write only under analysis/deepseek/, no Kaggle, no web, no push/submit).

## Facts
- Public notebooks now score 0.514 (we are at 0.511). Local copies (read-only):
  `ref_notebooks/p514/<name>/<name>.ipynb` for: casmi26-0-514-exp355-ice-gl-guarded-h1n1 (kozykappa),
  casmi26-0-514-what-moved-the-board-78-arms (alexchilton, = adityaraj0612 exp355 verbatim),
  casmi26-exp369-0514-nlcr1-gl065, casmi26-exp367-0514-top40-lam06 (shalukumari456),
  casmi26-exp365-parent512-icegl065-r1lock (adityaraj0612), casmi-e120-verbatim-aditya-0514-icegl (jnliang).
- Our 0.511 base: `kaggle/a511-nist/casmi26-a511-nist.ipynb`.
- The 0.514 gain is the last cell "Forward MS/MS Isomer Fusion: ICEBERG 2.1 + GLACIER" (rerank_multi of same-formula
  isomer groups inside the final top 25; lambdas 0.5/0.5; min_covered 2). Extra datasets: ahmedberatozer/casmi26-iceberg,
  ahmedberatozer/casmi26-glacier.

## Do
1. Diff the 6 public notebooks cell by cell (code only; ignore markdown). Table: notebook x every knob that differs
   (ICEGL_GL_POLICY, lambdas, top-K, NPX_LAM, NLC, r1lock, min_covered, base, ...) and the score each claims in its
   title/markdown.
2. Diff kozykappa (kz) vs our a511-nist: which cells/knobs differ apart from the fusion cell?
3. Read the fusion cell end to end. Explain in 10 lines: which molecules it touches, how ranks change, what can make it
   skip (time budget, missing site, CPU vs GPU - it uses torch.cuda if available else cpu).
4. Propose up to 5 NEW one-change tests on top of kz, each with: exact (old, new) string pair that occurs exactly once
   in kz (verify the count), why it should help, and the evidence (another notebook's score, a measured number).
   Prefer knobs that two notebooks disagree on and that no notebook has tried yet.
Write `analysis/deepseek/p514_diff.md` (verdict/ranked test list first). Python: `python -I -X utf8`.
