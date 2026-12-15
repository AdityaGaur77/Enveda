# TASK_AN_PAIR — learn which retrieved neighbours are the true analogues (MS2DeepScore-style anchor re-ranker)
an_ret.md: an oracle choosing the best-Tanimoto 5 anchors from the SAME retrieved pool gives +0.09 over modified cosine (warm and
cold). Hand-made spectral measures cannot find them. Idea: train a small pair model on data/train.parquet (GROUP split by
InChIKey-14, no bench molecules or their keys in training) that predicts Tanimoto(structure_a, structure_b) from features of two
spectra (modified cosine, entropy sim, neutral-loss cosine, shared-peak counts, precursor mass difference, binned-peak vectors
via a light MLP or LightGBM on pair features). Use it to pick the 5 anchors from the top-100 retrieved. Measure on the analog
bench warm and cold (analog_deployed*.py): mrr5, gain, CI, time cost on Kaggle CPU. The model must ship as a small file
embedded in the notebook (base64, keep notebook < 1,048,576 bytes) or be trained inside the notebook within ~10 min.
Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit, no NIST data. Verdict first; NO-GO is fine.
If GO: patched notebook from kaggle/p514-analog/casmi26-p514-analog.ipynb saved as analysis/deepseek/casmi26-p514-anpair.ipynb.
Write analysis/deepseek/an_pair.md.
