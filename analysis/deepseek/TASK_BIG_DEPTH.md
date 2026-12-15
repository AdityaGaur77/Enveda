# Big idea job K: dig deeper into PubChem by spectrum, not by popularity

Read `analysis/deepseek/TASK_BIG_COMMON.md` first (rules: write only under analysis/deepseek/, no Kaggle,
no web, no push/submit). Then read `analysis/deepseek/big_presence.md` (DeepSeek's result).

## The fact you start from
- 88.7 % of timsTOF "class 3" truths (truth not in our 25) ARE in the PubChem tier the notebook already ships
  (`ext/ahmedberatozer__casmi26-pubchem-tier`: pc_mass.npy, pc_off.npy, pc_smiles.npy; 105.9 M rows).
- Inside the +-10 ppm window (~8,300 rows) the truth's documentation-popularity rank is median 2,690.
  Only 2 % are in the popularity top-60, so the channel never sees them.

## Questions (answer each with numbers)
1. HOW does `kaggle/a511-nist/casmi26-a511-nist.ipynb` pick PubChem-tier candidates today? The pipeline is
   embedded as `FROZEN_B64` (cell 12): decode it (base64 -> maybe gzip -> text) into
   `analysis/deepseek/frozen_decoded.py` and find the PubChem-tier step. Report: the window (ppm), the
   pre-cut (popularity top-K? K=?), which scorer runs after the cut, and which molecules use the channel.
2. CHEAP DEEP RANKER. For each window, rank ALL rows (not a popularity top-K) by a cheap score that uses
   the spectrum: e.g. predicted fingerprint (from a fold-safe model) vs RDKit fingerprint of each row,
   or formula/subformula fit of the MS2 peaks, or popularity + that score. Measure the truth's rank.
   - LEAK RULE: the scorer must not have trained on the test structures. Use
     `ext/sanpier__casmi-spectrum-model-v1` (best_validation_model.pt was trained WITHOUT its validation
     split; molecules.parquet gives split=validation) or the fold-safe FPNet
     (`dmitriigluzdov/casmi26-fold-safe-fpnet`, check `ext/` for a local copy and its fold files).
     Say which one you used and prove the truths were held out.
   - Population: timsTOF truths from the held-out split that are in the PubChem tier (sample 300 is fine;
     RDKit on 8,300 rows x 300 = 2.5 M mols - sample windows or subsample rows and say how).
   - Report: truth rank under popularity only vs your score vs blend; share of truths in top-25 / top-60 /
     top-200 for each.
3. GAIN ARITHMETIC. If X % of class-3 truths reach top-60 by your score and the existing reranker then puts
   them at rank r, what is the MRR gain on ~125 molecules (class 3 ~ 40-45 %)? Use the formula in
   big_presence.md.
4. COST on Kaggle: rows per molecule x molecules (~2,500 test molecules? check data/) x cost per row.
   Must fit in the 9 h run budget next to the current pipeline. Say if it needs precomputed tier
   fingerprints (the notebook may already load 6,930-bit tier fingerprints - check).

## Output
`analysis/deepseek/big_depth.md`: verdict first (GO / NO-GO with the number that decides), then the 4
answers, then the exact notebook change you would make (cell, function, lines) if GO. Scripts go in
`analysis/deepseek/big_depth_*.py`. Python: `python -I -X utf8`.
