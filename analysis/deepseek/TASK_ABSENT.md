# TASK_ABSENT — anatomy of the 39-44 % "absent" truths (the only big pot, budget.md)
On the leak-free sim (work/out_v66-sim0..5, budget.md method), for every truth NOT in the final top 25:
1. Where is it? not generated at all / in pool but cut before reranking (which stage, which cap) / in PubChem window at rank r
   (histogram of r and of window size) / wrong formula or adduct chosen.
2. For the ones in a window: which scorer would rank it highest (fingerprint/neural score, ICE, GL, prior)? Is the truth's
   first-stage score close to the cut line (cheap to rescue) or far (needs a new scorer)?
3. Is there a cheap structural rescue the six closed attempts did NOT try (budget.md item 4)? e.g. a different cap per
   window size, formula-level re-voting across adducts, two-pass retrieval. Give the size of each with a CI.
Rules: write only under analysis/deepseek/. No Kaggle, no web, no push, no submit. Verdict first; NO-GO is fine.
Write analysis/deepseek/absent.md.
