# Ideas 2026-11-08 (web-search only; Kaggle discussion pages NOT readable with WebFetch: returns title only)
Sources: arXiv 2601.17204 SpecBridge (HassounLab/SpecBridge, HF YinkaiW/SpecBridge, MIT, needs DreaMS ckpt + Derify/ChemBERTa_augmented_pubchem_13m);
arXiv 2511.06259 GLMR (contrastive retrieve + generative rerank); arXiv 2602.16507 (contrastive losses, same-formula set);
arXiv 2510.23746 test-time tuned LM (ICLR26); arXiv 2604.16648 FRIGID (diffusion LM, inference-time fix); arXiv 2606.19624 MassSpecGym audit (v1.5 leak-free).
Third-party READMEs: test ~400 molecules / ~2500 spectra, MRR@25, InChIKey14 after tautomer canon.
Ranked ideas (all UNTESTED, evidence is from MassSpecGym not natural products):
1 Likelihood rerank with a de novo generator (FRIGID / test-time-tuned LM): score each pool candidate by log p(SMILES|spectrum, formula).
2 SpecBridge cosine score as one more z-feature, restricted to same-formula rivals.
3 Class consistency: predict NPClassifier pathway/superclass from spectrum, penalise candidates with other class.
4 GLMR-style pairwise generative check: generate top-k, tanimoto-to-generated as feature.
5 Learned listwise rank fusion with per-formula-window-size weights (window-size dependent z weights).
6 Per-CE consistency vote (score each CE separately, take min/median).
