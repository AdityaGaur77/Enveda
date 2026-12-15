# Job: build the VT2 (two-step virtual derivative) patch for the a511-nist notebook

Rules: TASK_BIG_COMMON.md (write only under analysis/deepseek/, no Kaggle, no web, no push/submit).
Background: `analysis/deepseek/big_class3.md` Idea 1 (GLM). One-step VT0 misses 4-18 % of class-3 truths;
two-step derivatives cover 12/12 of those misses. Expected +0.004-0.008.

## Do
1. Find the VT channel in `kaggle/a511-nist/casmi26-a511-nist.ipynb` (search cells for VT_RULE, vt_lists,
   derive, matching_transforms; the frozen part is base64 in cell 12 - decoded copy at
   `analysis/deepseek/frozen_decoded.py`). Report: which cell builds the VT window, how transforms are applied,
   the K=50 cut, the merge rule, and the per-molecule time budget.
2. Write `analysis/deepseek/patch_vt2.py` defining `P_VT2 = [(old, new), ...]`: exact string pairs for
   `kaggle/p500/make_variant.py` (same style as `analysis/deepseek/patch1130.py`). The change: for a molecule
   whose one-step window has NO row within the ppm window (or fewer than N rows - pick N and say why),
   also generate two-step products (max_steps=2), cap at 20,000 rows per molecule, score them with the
   unchanged scorer, and let the unchanged merge decide. Fail closed: any exception -> one-step result.
   Print one log line `[vt2] molecules=<n> rows=<n> seconds=<s>`.
3. Verify: every `old` occurs EXACTLY ONCE in the target cell source (print the counts). Run the new two-step
   function locally on 5 molecules from `work/isobench/bench.json` or `out_class3/reach_twostep.csv`
   misses; report rows and seconds each, and whether the truth appears.
4. Cost estimate for ~2,500 test molecules (check data/ for the real count) x fraction that triggers.
   Must fit 9 h with the current run (current run time: see a511 logs if present, else assume 5 h).

## Output
`analysis/deepseek/vt2_patch.md`: verdict (READY / NOT READY + why), the 4 answers, and the exact
make_variant line I should add (`V['vt2'] = list(_pv.P_VT2)`). Python: `python -I -X utf8`.
