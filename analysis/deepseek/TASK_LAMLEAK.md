# TASK_LAMLEAK — is the lambda bench leaky?
Context: p514_diff.md section 5a. Bench p514_bench5.py (1,387 molecules) says raising the fusion lambdas helps
(kz [0.5,0.5] -> [0.5,1.25] = +0.0356). GLACIER was trained on MassSpecGym (ext/massspecgym/MassSpecGym.tsv, fold column).
The glsim idea died because 39/44 truths were in the MSG train fold (glsim_patch.md section A).
Do:
1. Count bench truths by MSG fold (InChIKey-14). Count candidates (rivals) in MSG too.
2. Re-run the lambda table of 5a on ONLY molecules whose truth is NOT in MSG (any fold). Same rows.
3. If n is small, also show the MSG-train subset, so we see the gap.
4. Verdict first: for each of [0.65,0.65], [0.5,0.85], [0.5,1.0], [0.5,1.25], [0.35,0.65]: GO / NO-GO on the clean subset.
Write: analysis/deepseek/lam_leak.md (verdict first). Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit.
