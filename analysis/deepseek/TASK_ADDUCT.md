# TASK_ADDUCT — molecules the ICE/GL fusion never touches
kaggle/p514-kz fusion cell (last code cell) scores only [M+H]+ spectra (H1N1 policy: NH4 / M-H2O+H relabelled as M+H).
GLACIER also supports [M+Na]+ (memory: COCONUT [M+H]+/[M+Na]+ sims). Negative mode is ~7% of molecules.
Do:
1. In data/test.parquet (visible) and from train.parquet adduct mix (proxy for hidden), what fraction of molecules have
   NO usable [M+H]+ spectrum (only Na, K, neg, other)? Those get zero fusion help today.
2. For [M+Na]+-only molecules: on the MSG-free bench (lam_leak.md method, lamleak_run2.py), does GLACIER [M+Na]+ scoring
   help rank-1 like it does for [M+H]+? Gates as in lam_leak.md.
3. For negative mode: is any non-NIST forward model / reference available offline? If not, say so.
4. If GO: exact patch for the fusion cell (old/new, old once, compiles, notebook < 1,048,576 bytes).
Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first. NO-GO is fine.
Write analysis/deepseek/adduct.md.
