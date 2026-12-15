# AN_SUBPAT — biosynthetic substitution-pattern prior for position isomers
Read analysis/deepseek/ideas2_dsf.md idea 6 and analysis/deepseek/an_iso75.md (T1 = 32 position moves).
Nature makes some ring substitution patterns far more often than others (catechol 3,4-diOH, 3-OMe-4-OH, flavonoid 5,7-diOH
A ring, 4'-OH B ring). Score same-formula isomers by how common their substitution pattern is across NP structures, NOT by
how popular the compound is.
1. Build pattern counts from natural-product SMILES already in the repo (find COCONUT/LOTUS/NP tables: grep work/ and data/ and
   dmitriigluzdov natural-product-knowledge-table copies; do NOT use the 234 judge truths or their InChIKey14 in the counts).
   Pattern = per aromatic ring, the ordered ring-position code of substituent types (OH, OMe, O-glyc, C=O, alkyl), canonical.
2. Direction test on the same-formula truth/impostor pairs in analysis/deepseek/work/iso75_final.csv: how often does the truth
   have the more common pattern? Base rate: same test for pairs where the SHIPPED rank 1 is the truth vs its best same-formula
   rank 2-5 rival (work/out_v69-fair{0,1,2}/rank_rows.parquet). Partial out PubChem popularity (is the signal still there
   within pairs where popularity agrees?).
3. Only if the truth side wins clearly above the base rate: one frozen rule on md5 fit half, test-half tie-averaged dMRR@25,
   bootstrap CI, W/L.
4. Write analysis/deepseek/an_subpat.md (<= 500 words). Line 1 = PENDING while working.
No edits to kaggle/ or HANDOFF.md. No pushes, no submits. Do not use gl/ice columns as signals.

ANTIALGORITHM (required, also for all research and reading): load the antialgorithm skill (opencode skill "antialgorithm", same text as analysis/deepseek/ANTIALGORITHM.md). Before you design anything, write down the 3 approaches most people would try first and do not use them unless a fact about this project forces it. For each choice you make, apply the 3 checks: could it fit another project, is it what most would try first, can you give one sentence why it fits HERE. Start the report with a short "Defaults rejected" section listing what you rejected and why.
